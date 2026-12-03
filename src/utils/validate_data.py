import great_expectations as ge
import pandas as pd
from typing import Tuple, List

def validate_telco_data(df) -> Tuple[bool, List[str]]:

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    ge_df = ge.dataset.PandasDataset(df)

    # Customer ID
    ge_df.expect_column_to_exist('customerID')
    ge_df.expect_column_values_to_not_be_null('customerID')

    # Core Demographic
    ge_df.expect_column_to_exist('gender')
    ge_df.expect_column_to_exist('Partner')
    ge_df.expect_column_to_exist('Dependents')

    # Service Features
    ge_df.expect_column_to_exist('PhoneService')
    ge_df.expect_column_to_exist('InternetService')
    ge_df.expect_column_to_exist('Contract')

    # Financial Features
    ge_df.expect_column_to_exist('tenure')
    ge_df.expect_column_to_exist('MonthlyCharges')
    ge_df.expect_column_to_exist('TotalCharges')


    # Logical Constraints

    ge_df.expect_column_values_to_be_in_set('gender', ['Male', 'Female'])
    ge_df.expect_column_values_to_be_in_set('Partner', ['Yes', 'No'])
    ge_df.expect_column_values_to_be_in_set('Dependents', ['Yes', 'No'])

    ge_df.expect_column_values_to_be_in_set('Contract', ['Month-to-month', 'One year', 'Two year'])
    ge_df.expect_column_values_to_be_in_set('InternetService', ['DSL', 'Fiber optic', 'No'])


    # Numeric Range Validation

    ge_df.expect_column_values_to_be_between('tenure', min_value=0)
    ge_df.expect_column_values_to_be_between('MonthlyCharges', min_value=0)
    ge_df.expect_column_values_to_be_between('TotalCharges', min_value=0)

    
    # Statistical Validation

    ge_df.expect_column_values_to_be_between('tenure', min_value=0, max_value=120)
    ge_df.expect_column_values_to_be_between('MonthlyCharges', min_value=0, max_value=200)

    ge_df.expect_column_values_to_not_be_null('tenure')
    ge_df.expect_column_values_to_not_be_null('MonthlyCharges')
    

    # Consistency Check

    ge_df.expect_column_pair_values_A_to_be_greater_than_B(
        column_A = 'TotalCharges', 
        column_B= 'MonthlyCharges',
        or_equal = True,
        mostly = 0.95
    )

    results = ge_df.validate()

    failed_expectations = []
    for r in results['results']:
        if not r['success']:
            failed_expectations.append(r['expectation_config']['expectation_type'])

    total_checks = len(results['results'])
    passed_checks = sum(1 for r in results['results'] if r['success'])
    failed_checks = total_checks - passed_checks

    if results['success']:
        print(f'Data Validation Success: {passed_checks/total_checks} checks successful')
    else:
        print(f'Data Validation Failure: {failed_checks/total_checks} checks unsuccessful')
        print(f'Failed Expectations: {failed_expectations}')

    return results['success'], failed_expectations
