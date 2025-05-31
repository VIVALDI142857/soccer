def from_py_to_clickhouse(df, not_nullable=[]):
    import pandas as pd
    import re
    dtypes = df.dtypes
    df = pd.DataFrame(dtypes).reset_index()
    for i in range(df[0].shape[0]):
        df.loc[i, 0] = f'{df.loc[i, 0]}'
        if re.search('object', df.loc[i, 0]) is not None:
            df.loc[i, 0] = 'string'
        df.loc[i, 0] = df.loc[i, 0].capitalize()
        
    df[0] = df.apply(lambda x: f'Nullable({x[0]})' if x['index'] not in not_nullable else x[0], axis=1)
    for i in range(df.shape[0]):
        print(f'{df["index"][i]} {df[0][i]},')