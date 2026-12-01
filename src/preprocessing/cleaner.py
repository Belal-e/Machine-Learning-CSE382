import pandas as pd
import numpy as np
import seaborn as sns
#import scipy.stats as stats
#import src.data.loader as ld

def clean(datafile=r'data\Raw_data\H2.csv'):
    #Import Source File for Preprocessing EDA Cleanup
    #datafile= r'..\..\data\Raw_data\H2.csv' #Enter File Path Here

    #df = ld.load_dataset(datafile)
    df = pd.read_csv(datafile)
    #print(f"Original number of rows: {df.shape[0]}")
    #print(df.head())
    #print(df.info())

    #Handling Null Values ------------

    #isolate text columns 
    text_cols = df.select_dtypes(include=['str']).columns

    df[text_cols] = df[text_cols].replace("NULL", "Unknown")
    df[text_cols] = df[text_cols].replace("       NULL", "Unknown")

    df[text_cols] = df[text_cols].fillna("Unknown")

    #isolate numerical columns (integers and floats)
    num_cols = df.select_dtypes(include=['number']).columns

    df[num_cols] = df[num_cols].fillna(0)

    #print("\nTo be removed/handled:")
    #Flag and count duplicate entries -----------
    duplicate_count = df.duplicated().sum()
    #print(f"Total duplicate rows: {duplicate_count}")

    #flag invalid entries like negative adults or negative lead time
    invalid_adults = df[df['Adults'] < 0]
    invalid_leadtime = df[df['LeadTime'] < 0]

    #Find rows where Adults, Children, and Babies are ALL 0
    invalid_bookings = df[(df['Adults'] == 0) & (df['Children'] == 0) & (df['Babies'] == 0)]
    # print(f"Invalid bookings (0 guests): {len(invalid_bookings)}")

    #Drop invalid bookings (0 total guests) by keeping only valid ones
    df = df[(df['Adults'] + df['Children'] + df['Babies']) > 0]

    #Drop all duplicate rows permanently
    df.drop_duplicates(inplace=True)

    #Print final shapes to verify the purge
    # print(f"\nFinal number of rows: {df.shape[0]}")
    # print(f"\nFinal dataset shape after cleaning: {df.shape}")

    # Coverting 'ReservationStatusDate' to datetime format instead of string format
    df['ReservationStatusDate'] = pd.to_datetime(df['ReservationStatusDate'])
    #print(df['ReservationStatusDate'].head())

    # Converting Children from float to int
    #print(df['Children'].dtype)
    df['Children'] = df['Children'].astype(int)

    # Converting 'Agent' from string to int   (CAUTION: Check whether it is worthy or not since numbers in 'Agent' represent an ID not a numerical value)
    # print(df['Agent'].dtype)
    # df['Agent'] = df['Agent'].replace('Unknown', np.nan)  # Replace 'Unknown' with NaN
    # df['Agent'] = df['Agent'].astype('Int64')

    # Dropping the 'Company' column as it has too many missing values
    df.drop(columns=['Company'], inplace=True) # 94.8% of its values were “Unknown”, so it carries almost no information.

    # Classifying columns

    # Categorical Columns (11 out of 30 columns)
    categorical_columns = df.select_dtypes(include=['str']).columns.to_list() #belal: changed this from str to object #khaled: changed back to str, works and without a warning
    # print("Categorical Columns:", categorical_columns)
    # print("Count:", len(categorical_columns))

    # Integer Columns (12 out of 30 columns)
    integer_columns = df.select_dtypes(include=['int64']).columns.difference(['IsCanceled', 'IsRepeatedGuest', 'ArrivalDateYear', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth']).to_list()
    # print("Integer Columns:", integer_columns)
    # print("Count:", len(integer_columns))

    # Calendar Columns (3 out of 30 columns)
    calendar_columns = ['ArrivalDateYear', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth']
    # print("Calendar Columns:", calendar_columns)
    # print("Count:", len(calendar_columns))

    # Float Columns (1 out of 30 columns)
    float_columns = df.select_dtypes(include=['float64']).columns.to_list()
    # print("Float Columns:", float_columns)
    # print("Count:", len(float_columns))

    # Integer categorical columns (2 out of 30 columns)
    integer_categorical_columns = ['IsCanceled', 'IsRepeatedGuest']
    # print("Integer Categorical Columns:", integer_categorical_columns)
    # print("Count:", len(integer_categorical_columns))

    # Date Columns (1 out of 30 columns)
    date_columns = df.select_dtypes(include=['datetime64']).columns.to_list()
    # print("Date Columns:", date_columns)
    # print("Count:", len(date_columns))

    #Removing outliers
    
    lower_bound = 0
    upper_bound = df['ADR'].quantile(0.99)
    df = df[(df['ADR'] >= lower_bound) & (df['ADR'] <= upper_bound)]

    upper_bound = df['LeadTime'].quantile(0.99)
    df = df[(df['LeadTime'] >= lower_bound) & (df['LeadTime'] <= upper_bound)]

    #Split reservation status date into year, month, and day columns
    df['ReservationStatusYear'] = df['ReservationStatusDate'].dt.year
    df['ReservationStatusMonth'] = df['ReservationStatusDate'].dt.month
    df['ReservationStatusDay'] = df['ReservationStatusDate'].dt.day

    df.drop(columns=['ReservationStatusDate'], inplace=True)

    calendar_columns.append('ReservationStatusYear')
    calendar_columns.append('ReservationStatusMonth')
    calendar_columns.append('ReservationStatusDay')

    return df, [categorical_columns, integer_columns, calendar_columns, float_columns, integer_categorical_columns]

if __name__ == "__main__":
    datafile= r"..\..\data\Raw_data\H2.csv" #Enter File Path Heree
    clean(datafile)