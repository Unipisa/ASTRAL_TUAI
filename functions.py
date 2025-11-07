import pandas as pd

def tag_non_continuous_datetimes(datetime_index, num_continuous=10):
    """
    Tags datetimes that are not part of a sequence of `num_continuous` consecutive datetimes.

    Args:
        datetime_index: A pandas DatetimeIndex.
        num_continuous: The number of consecutive datetimes to check for (default is 10).

    Returns:
        A pandas Series with the same index as the input, where values are True for continuous
        datetimes and False for non-continuous datetimes.
    """

    tags = pd.Series(index=datetime_index, data=False)  # Initialize all tags as False

    for i in range(len(datetime_index) - num_continuous + 1):
        current_sequence = datetime_index[i:i + num_continuous]
        try:
            expected_sequence = pd.date_range(start=current_sequence[0], periods=num_continuous, freq=pd.infer_freq(current_sequence))
            if current_sequence.equals(expected_sequence):
                tags.iloc[i:i + num_continuous] = True
        except ValueError: #Handles cases where infer_freq fails, marking them as non-continuous.
            continue
    return tags

# Example Usage
#cont_date_index = pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-06', '2024-01-07', '2024-01-08', '2024-01-09', '2024-01-10', '2024-01-11', '2024-01-12'])
#noncont_date_index = pd.to_datetime(['2023-12-22','2023-12-23','2023-12-24','2023-12-25','2023-12-26','2023-12-27',
#                                     '2023-12-28','2023-12-29', '2023-12-30', #'2023-12-31', #'2024-01-01', #'2024-01-02', 
#                                     '2024-01-04', '2024-01-05', '2024-01-06', '2024-01-07', '2024-01-08', '2024-01-09', '2024-01-10', '2024-01-11', '2024-01-12', '2024-01-13', '2024-01-14', '2024-01-15'])

#tags_cont = tag_non_continuous_datetimes(cont_date_index)
#tags_noncont = tag_non_continuous_datetimes(noncont_date_index)

#print("Tags for Continuous Datetime Index:\n", tags_cont)
#print("\nTags for Non-Continuous Datetime Index:\n", tags_noncont)


def split_dataframe(df, num_folds=8):
  """Splits a DataFrame with a DateTimeIndex into folds.

  Args:
    df: The input DataFrame with a DateTimeIndex.
    num_folds: The number of folds to create.

  Returns:
    A list of DataFrames, each representing a fold.
    Returns None if the DataFrame doesn't have a DateTimeIndex or if an error occurs.
  """
  if not isinstance(df.index, pd.DatetimeIndex):
    print("Error: DataFrame index is not a DateTimeIndex.")
    return None

  try:
    # Calculate the size of each fold in terms of days (two weeks = 14 days)
    fold_size = 14  
    total_days = len(df)
    fold_length = total_days // num_folds

    folds = []
    start_index = 0
    for i in range(num_folds):
        end_index = start_index + fold_length
        if i == num_folds - 1: #ensure that the last fold gets all the remaining elements.
            folds.append(df.iloc[start_index:])
        else:
            folds.append(df.iloc[start_index:end_index])
        start_index = end_index
    return folds

  except Exception as e:
    print(f"An error occurred: {e}")
    return None

# Example usage (assuming you hmodelsave a DataFrame called 'df' with a DateTimeIndex):
# Replace this with your actual DataFrame and DateTimeIndex
# Example DataFrame
#dates = pd.date_range(start='2024-01-01', periods=100)  # Example DateTimeIndex
#data = {'value': range(100)}
#df = pd.DataFrame(data, index=dates)

#folds = split_dataframe(df)

#if folds:
#  for i, fold in enumerate(folds):
#    print(f"Fold {i+1}:")
#    print(fold)
#    print("-" * 20)

def split_dataframe_by_month(df):
    """Splits a DataFrame with a DateTimeIndex into monthly folds.

    Args:
      df: The input DataFrame with a DateTimeIndex.

    Returns:
      A dictionary where keys are the starting dates of each month and values
      are the corresponding DataFrames for that month.
      Returns None if the DataFrame doesn't have a DateTimeIndex.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        print("Error: DataFrame index is not a DateTimeIndex.")
        return None

    monthly_folds = {}
    for month_start in pd.date_range(start=df.index.min(), end=df.index.max(), freq='MS'):
        month_end = month_start + pd.offsets.MonthEnd(0)  # End of the month
        monthly_data = df[(df.index >= month_start) & (df.index <= month_end)]
        if not monthly_data.empty:
            monthly_folds[month_start.strftime('%Y-%m-%d')] = monthly_data

    return monthly_folds


def split_dataframe_by_datetime_gaps(df, freq='min'):
    """
    Splits a DataFrame or Series with a DateTimeIndex into multiple chunks
    based on gaps in the index.

    Args:
        df: A pandas DataFrame or Series with a DateTimeIndex.
        freq: Expected frequency as a string (e.g., 'min', 'H', 'D').

    Returns:
        A list of DataFrames or Series, each representing a continuous block.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Input must have a DateTimeIndex.")

    df = df.sort_index()
    expected_delta = pd.to_timedelta(f"1{freq}")
    time_deltas = df.index.to_series().diff() > expected_delta
    split_points = df.index[time_deltas].tolist()

    result = []
    start_idx = 0
    for split_time in split_points:
        split_pos = df.index.get_loc(split_time)
        chunk = df.iloc[start_idx:split_pos]
        if not chunk.empty:
            result.append(chunk)
        start_idx = split_pos
    final_chunk = df.iloc[start_idx:]
    if not final_chunk.empty:
        result.append(final_chunk)

    return result
