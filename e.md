---------------------------------------------------------------------------
ArrowTypeError                            Traceback (most recent call last)
Cell In[7], line 36
     34     # Salvar cache
     35     print('   Salvando cache...')
---> 36     train_features.to_parquet(CACHE_FILES['train_features'], index=False)
     37     val_features.to_parquet(CACHE_FILES['val_features'], index=False)
     39 print(f'\n📊 Features criadas:')

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pandas/util/_decorators.py:333, in deprecate_nonkeyword_arguments.<locals>.decorate.<locals>.wrapper(*args, **kwargs)
    327 if len(args) > num_allow_args:
    328     warnings.warn(
    329         msg.format(arguments=_format_argument_list(allow_args)),
    330         FutureWarning,
    331         stacklevel=find_stack_level(),
    332     )
--> 333 return func(*args, **kwargs)

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pandas/core/frame.py:3118, in DataFrame.to_parquet(self, path, engine, compression, index, partition_cols, storage_options, **kwargs)
   3037 """
   3038 Write a DataFrame to the binary parquet format.
   3039 
   (...)
   3114 >>> content = f.read()
   3115 """
   3116 from pandas.io.parquet import to_parquet
-> 3118 return to_parquet(
   3119     self,
   3120     path,
   3121     engine,
   3122     compression=compression,
   3123     index=index,
   3124     partition_cols=partition_cols,
   3125     storage_options=storage_options,
   3126     **kwargs,
   3127 )

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pandas/io/parquet.py:482, in to_parquet(df, path, engine, compression, index, storage_options, partition_cols, filesystem, **kwargs)
    478 impl = get_engine(engine)
    480 path_or_buf: FilePath | WriteBuffer[bytes] = io.BytesIO() if path is None else path
--> 482 impl.write(
    483     df,
    484     path_or_buf,
    485     compression=compression,
    486     index=index,
    487     partition_cols=partition_cols,
    488     storage_options=storage_options,
    489     filesystem=filesystem,
    490     **kwargs,
    491 )
    493 if path is None:
    494     assert isinstance(path_or_buf, io.BytesIO)

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pandas/io/parquet.py:191, in PyArrowImpl.write(self, df, path, compression, index, storage_options, partition_cols, filesystem, **kwargs)
    188 if index is not None:
    189     from_pandas_kwargs["preserve_index"] = index
--> 191 table = self.api.Table.from_pandas(df, **from_pandas_kwargs)
    193 if df.attrs:
    194     df_metadata = {"PANDAS_ATTRS": json.dumps(df.attrs)}

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pyarrow/table.pxi:4795, in pyarrow.lib.Table.from_pandas()

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pyarrow/pandas_compat.py:650, in dataframe_to_arrays(df, schema, preserve_index, nthreads, columns, safe)
    648     for i, maybe_fut in enumerate(arrays):
    649         if isinstance(maybe_fut, futures.Future):
--> 650             arrays[i] = maybe_fut.result()
    652 types = [x.type for x in arrays]
    654 if schema is None:

File /usr/lib/python3.10/concurrent/futures/_base.py:451, in Future.result(self, timeout)
    449     raise CancelledError()
    450 elif self._state == FINISHED:
--> 451     return self.__get_result()
    453 self._condition.wait(timeout)
    455 if self._state in [CANCELLED, CANCELLED_AND_NOTIFIED]:

File /usr/lib/python3.10/concurrent/futures/_base.py:403, in Future.__get_result(self)
    401 if self._exception:
    402     try:
--> 403         raise self._exception
    404     finally:
    405         # Break a reference cycle with the exception in self._exception
    406         self = None

File /usr/lib/python3.10/concurrent/futures/thread.py:58, in _WorkItem.run(self)
     55     return
     57 try:
---> 58     result = self.fn(*self.args, **self.kwargs)
     59 except BaseException as exc:
     60     self.future.set_exception(exc)

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pyarrow/pandas_compat.py:625, in dataframe_to_arrays.<locals>.convert_column(col, field)
    620 except (pa.ArrowInvalid,
    621         pa.ArrowNotImplementedError,
    622         pa.ArrowTypeError) as e:
    623     e.args += (
    624         f"Conversion failed for column {col.name} with type {col.dtype}",)
--> 625     raise e
    626 if not field_nullable and result.null_count > 0:
    627     raise ValueError(f"Field {field} was non-nullable but pandas column "
    628                      f"had {result.null_count} null values")

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pyarrow/pandas_compat.py:619, in dataframe_to_arrays.<locals>.convert_column(col, field)
    616     type_ = field.type
    618 try:
--> 619     result = pa.array(col, type=type_, from_pandas=True, safe=safe)
    620 except (pa.ArrowInvalid,
    621         pa.ArrowNotImplementedError,
    622         pa.ArrowTypeError) as e:
    623     e.args += (
    624         f"Conversion failed for column {col.name} with type {col.dtype}",)

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pyarrow/array.pxi:365, in pyarrow.lib.array()

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pyarrow/array.pxi:91, in pyarrow.lib._ndarray_to_array()

File ~/hackathon-forecast-2025/venv/lib/python3.10/site-packages/pyarrow/error.pxi:92, in pyarrow.lib.check_status()

ArrowTypeError: ("Expected bytes, got a 'int' object", 'Conversion failed for column tipo_loja with type object')