from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class GroupTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, ticket_group_size=False, fare_per_ticket_member=False):
        self.ticket_group_size = ticket_group_size
        self.fare_per_ticket_member = fare_per_ticket_member

    def fit(self, X, y=None):
        self.ticket_counts_ = X['Ticket'].value_counts()
        
        return self

    def transform(self, X):
        X_transformed = X.copy()
        ticket_group_size = (
            X['Ticket']
            .map(self.ticket_counts_)
            .fillna(1)
        )
        if self.ticket_group_size:
            X_transformed['TicketGroupSize'] = ticket_group_size
        if self.fare_per_ticket_member:
            X_transformed['FarePerTicketMember'] = X_transformed['Fare'] / ticket_group_size
        return X_transformed
    
class GroupAgeImputer(TransformerMixin, BaseEstimator):

    def __init__(self, group_columns):
        self.group_columns = group_columns

    def fit(self, X, y=None):
        self.global_median_ = X['Age'].median()

        self.group_medians_ = (
            X.groupby(self.group_columns)['Age']
            .median()
        )

        return self

    def transform(self, X):
        X_transformed = X.copy()

        if len(self.group_columns) == 1:
            group_values = X_transformed[self.group_columns[0]]
        else:
            group_values = pd.Series(
                list(map(tuple, X_transformed[self.group_columns].to_numpy())),
                index=X_transformed.index
            )

        group_age = group_values.map(self.group_medians_)

        X_transformed['Age'] = (
            X_transformed['Age']
            .fillna(group_age)
            .fillna(self.global_median_)
        )

        return X_transformed