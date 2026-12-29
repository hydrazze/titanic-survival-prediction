import numpy as np
import pandas as pd

def build_features(cfg, X):
    X = X.copy()
    
    family_size = X['SibSp'] + X['Parch'] + 1
   
    if cfg.feature_engineering.FamilySize.enabled:
        X['FamilySize'] = family_size
   
    if cfg.feature_engineering.IsAlone.enabled:
        X['IsAlone'] = np.where(family_size == 1, 1, 0)
   
    if cfg.feature_engineering.FamilyCategory.enabled:
        X['FamilyCategory'] = np.where(family_size == 1, 'Alone', 
                                        np.where((2 <= family_size) & (family_size <= 4), 'Small', 'Large'))
    
    if cfg.feature_engineering.AgeMissing.enabled:
        X['AgeMissing'] = np.where(X['Age'].isna(), 1, 0)
    
    if cfg.feature_engineering.Title.enabled or (
        cfg.age_imputation.enabled
        and 'Title' in cfg.age_imputation.group_columns
    ):
        title_title = X['Name'].str.extract(r',\s*([^.]+)\.', expand=False).str.strip()
        condition_title = [title_title == 'Mr',
                     title_title.isin(['Mrs', 'Mme']),
                     title_title.isin(['Miss', 'Mlle', 'Ms']),
                     title_title == 'Master']
        choices_title = ['Mr', 'Mrs', 'Miss', 'Master']
        X['Title'] = np.select(condition_title, choices_title, default='Rare')
    
    if cfg.feature_engineering.LogFare.enabled:
        X['LogFare'] = np.log(1 + X['Fare'])
    
    if cfg.feature_engineering.Deck.enabled:
        X['Deck'] = np.where(X['Cabin'].isna(), 'Unknown', X['Cabin'].str[0])
    
    if cfg.feature_engineering.HasCabin.enabled:
        X['HasCabin'] = np.where(X['Cabin'].isna(), 0, 1)
    
    if cfg.feature_engineering.TicketPrefix.enabled:
        title_ticketprefix = np.where(X['Ticket'].str.isdigit(), 'NoPrefix', X['Ticket'].str.replace(r'[\./\s\d]+', '', regex=True))
        condition_ticketprefix = [title_ticketprefix == 'NoPrefix',
                                  title_ticketprefix == 'PC',
                                  title_ticketprefix == 'CA',
                                  title_ticketprefix == 'A',
                                  title_ticketprefix == 'STONO',
                                  title_ticketprefix == 'SOTONOQ',
                                  title_ticketprefix == 'WC']
        choices_ticketprefix = ['NoPrefix', 'PC', 'CA', 'A', 'STONO', 'SOTONOQ', 'WC']
        X['TicketPrefix'] = np.select(condition_ticketprefix, choices_ticketprefix, default='Rare')
    
    if cfg.feature_engineering.FarePerFamilyMember.enabled:
        X['FarePerFamilyMember'] = X['Fare'] / family_size
    
    if cfg.feature_engineering.AgeGroup.enabled:
        X['AgeGroup'] = pd.cut(X['Age'], 
                               bins=[0, 11, 17, 34, 59, 150], 
                               labels=['Child', 'Teen', 'Young', 'Adult', 'Senior'], 
                               right=True).cat.add_categories('Unknown').fillna('Unknown')
    
    if cfg.feature_engineering.IsChild.enabled:
        X['IsChild'] = np.where(X['Age'] <= cfg.feature_engineering.IsChild.threshold, 1, 0)

    if cfg.feature_engineering.Sex_Pclass.enabled:
        X['Sex_Pclass'] = (
            X['Sex'] + '_' + X['Pclass'].astype(str)
        )

    if cfg.feature_engineering.Sex_FamilyCategory.enabled:
        family_category = np.where(
            family_size == 1, 'Alone',
            np.where(family_size <= 4, 'Small', 'Large')
        )

        X['Sex_FamilyCategory'] = (
            X['Sex'] + '_' + family_category
        )

    if cfg.feature_engineering.Sex_AgeGroup.enabled:
        age_group = pd.cut(
            X['Age'],
            bins=[0, 12, 18, 35, 60, np.inf],
            labels=['Child', 'Teen', 'Young', 'Adult', 'Senior'],
            right=False
        ).astype(object).fillna('Unknown')

        X['Sex_AgeGroup'] = X['Sex'] + '_' + age_group

    if cfg.feature_engineering.FarePclassProduct.enabled:
        X['FarePclassProduct'] = X['Fare'] * X['Pclass']

    if cfg.feature_engineering.FarePclassRatio.enabled:
        X['FarePclassRatio'] = X['Fare'] / X['Pclass']

    if cfg.feature_engineering.AgePclass.enabled:
        X['AgePclass'] = X['Age'] * X['Pclass']
    
    return X