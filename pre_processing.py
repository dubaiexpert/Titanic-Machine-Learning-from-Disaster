import pandas as pd


def pre_process_data(df):
    """
    Preprocess the DataFrame by adding columns,
    removing unnecessary columns, and
    converting categorical variables to One Hot Encoding.
    """
    # Add a Title column extracted from the Name column and
    # group Titles based on their social status or survival
    df = process_name_column(df)

    # Add a ticket first letter column based on the Ticket column
    # and group ticket prefixes based on their social status or survival
    df = process_ticket_column(df)

    # Add a deck column based on the Cabin column
    # and group decks based on their social status or survival
    df = process_cabin_column(df)

    # Add a family size column based on the SibSp and Parch columns
    # and group family sizes based on their social status or survival
    df = prcess_sibsp_parch_column(df)

    #  Remove columns that are not needed for the model
    df = remove_columns(df)

    # Convert categorical variables to One Hot Encoding
    df = convert_to_one_hot(df)

    # Convert data type
    df = set_cat_columns(df)

    return df


def process_name_column(df):
    """ Add a title column to the DataFrame based on the Name column
    """
    # Extract titles from the Name column
    df['Title'] = df['Name'].str.split(',').str[1].str.strip()
    df['Title'] = df['Title'].str.split('.').str[0].str.strip()

    # Group the Titles
    df["Title"] = df["Title"].apply(assign_label_title)

    # Create binary columns for specific titles
    # 1 if Title is Master, 0 otherwise
    # df['Is_master'] = (df['Title'] == 'Master').astype(int)

    # 1 if Title is Mr or Mrs, 0 otherwise
    df['Is_married'] = (df['Title'].isin(['Mr', 'Mrs'])).astype(int)

    return df


def process_ticket_column(df):
    """ Add a ticket first letter to the DataFrame based on the Ticket column
    """
    # Extract the first letter of the Ticket column
    df['Ticket_first'] = df['Ticket'].str[0]
    # Group the Ticket prefixes
    df["Ticket_first"] = df["Ticket_first"].apply(assign_label_ticket)

    # Add a column for ticket frequency
    ticket_frequency = df['Ticket'].value_counts()
    df['Ticket_frequency'] = df['Ticket'].map(ticket_frequency)
    df['Ticket_frequency'] = df['Ticket_frequency'].apply(
        assign_lable_ticket_frequency)

    return df


def process_cabin_column(df):
    """ Add a deck column to the DataFrame based on the Cabin column
    """
    # Extract the first letter of the Cabin column
    df['Deck'] = df['Cabin'].str[0]

    df['Has_cabin'] = df['Deck'].notnull().astype(int)
    # Group the deck
    df['Deck'] = df['Deck'].apply(assign_label_cabin)

    return df


def prcess_sibsp_parch_column(df):
    """ Add a family size column to the DataFrame
    """
    df['Family_size'] = df['SibSp'] + df['Parch'] + \
        1  # +1 for the passenger themselves
    # Group the family size
    df['Family_size'] = df['Family_size'].apply(assign_passenger_label)

    return df


def convert_to_one_hot(df):
    """ Convert categorical columns to One Hot Encoding
    """
    # convert categorical variables to One Hot Encoding
    categories = ['Pclass', 'Embarked', 'Ticket_first',
                  'Deck', 'Title', 'Family_size', 'Ticket_frequency']
    df = pd.get_dummies(columns=categories, data=df, drop_first=False)
    # Convert sex column to numeric values
    df['Sex'].replace({'male': 0, 'female': 1}, inplace=True)

    return df


def remove_columns(df):
    """ Remove unnecessary columns from the DataFrame
    """
    # Drop columns that are not needed for the model
    drop_columns = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'SibSp', 'Parch']
    df.drop(columns=drop_columns, inplace=True)

    return df


def assign_passenger_label(family_size):
    """" Group the family_size column
    """
    if family_size == 1:
        return "Alone"
    elif family_size <= 4:
        return "Small_family"
    else:
        return "Big_family"


def assign_label_ticket(first):
    ''' Group the Ticket column
    '''
    if first in ["F", "1", "P", "9"]:
        return "Ticket_high"
    elif first in ["S", "C", "2"]:
        return "Ticket_middle"
    else:
        return "Ticket_low"


def assign_label_title(title):
    ''' Group the Title column
    '''
    if title in ["the Countess", "Mlle", "Lady", "Ms",
                 "Sir", "Mme", "Mrs", "Miss", "Master"]:
        return "Title_high"
    elif title in ["Major", "Col", "Dr"]:
        return "Title_middle"
    else:
        return "Title_low"


def assign_label_cabin(cabin):
    ''' Group the Cabin column'''
    if cabin in ["D", "E", "B", "F", "C"]:
        return "Cabin_high"
    elif cabin in ["G", "A"]:
        return "Cabin_middle"
    else:
        return "Cabin_low"


def assign_lable_ticket_frequency(ticket_frequency):
    """ Group the Ticket frequency column
    """
    if ticket_frequency in [3, 2, 4]:
        return "Ticket_high"
    elif ticket_frequency in [1, 7]:
        return "Ticket_middle"
    else:
        return "Ticket_low"


def set_cat_columns(df):
    cat_cols = [
        'Sex',
        'Is_married',
        'Has_cabin',
        'Pclass_1',
        'Pclass_2',
        'Pclass_3',
        'Embarked_C',
        'Embarked_Q',
        'Embarked_S',
        'Ticket_first_Ticket_high',
        'Ticket_first_Ticket_low',
        'Ticket_first_Ticket_middle',
        'Deck_Cabin_high',
        'Deck_Cabin_low',
        'Deck_Cabin_middle',
        'Title_Title_high',
        'Title_Title_low',
        'Title_Title_middle',
        'Family_size_Alone',
        'Family_size_Big_family',
        'Family_size_Small_family',
        'Ticket_frequency_Ticket_high',
        'Ticket_frequency_Ticket_low',
        'Ticket_frequency_Ticket_middle',
    ]
    for col in cat_cols:
        # df[col] = df[col].astype('category')
        df[col] = df[col].astype(bool)

    return df
