"""Memory-bounded median imputation and construction of the logistic design."""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class ColumnMedianImputer(TransformerMixin, BaseEstimator):
    """Match SimpleImputer(median, add_indicator=True) one column at a time."""

    def __init__(self, input_columns=None):
        self.input_columns = input_columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(
            X.columns if self.input_columns is None else self.input_columns, dtype=object
        )
        self.n_features_in_ = len(self.feature_names_in_)
        self.dtype_ = np.result_type(*(X[name].dtype for name in self.feature_names_in_))
        self.statistics_ = np.full(self.n_features_in_, np.nan)
        self.kept_ = []
        self.missing_ = []
        for i, name in enumerate(self.feature_names_in_):
            values = X[name].to_numpy(copy=False)
            if np.isinf(values).any():
                raise ValueError(f"Infinite numerical feature: {name}")
            missing = np.isnan(values)
            if missing.any():
                self.missing_.append(name)
            if not missing.all():
                # np.median partitions this one-dimensional copy in place.
                self.statistics_[i] = np.median(values[~missing], overwrite_input=True)
                self.kept_.append(name)
        self.medians_ = dict(zip(self.feature_names_in_, self.statistics_, strict=True))
        self.output_columns_ = [(name, False) for name in self.kept_] + [
            (name, True) for name in self.missing_
        ]
        return self

    def columns(self, X, start, stop, rows=slice(None)):
        length = len(range(*rows.indices(len(X))))
        out = np.empty((length, stop - start), dtype=self.dtype_, order="F")
        for j, (name, indicator) in enumerate(self.output_columns_[start:stop]):
            src = X[name].to_numpy(copy=False)[rows]
            missing = np.isnan(src)
            if indicator:
                out[:, j] = missing
            else:
                out[:, j] = src
                out[missing, j] = self.medians_[name]
        return out

    def transform(self, X):
        return self.columns(X, 0, len(self.output_columns_))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            [f"missingindicator_{name}" if flag else name for name, flag in self.output_columns_],
            dtype=object,
        )


class LogisticDesign(TransformerMixin, BaseEstimator):
    """Scale columns in narrow blocks; populate the final design in row batches."""

    def __init__(self, numeric, categorical, batch_rows=8192, scale_width=8):
        self.numeric = numeric
        self.categorical = categorical
        self.batch_rows = batch_rows
        self.scale_width = scale_width

    def fit(self, X, y=None):
        self.imputer_ = None
        self.scalers_ = []
        self.num_width_ = 0
        self.cat_width_ = 0
        if self.numeric:
            # Working views keep the full input out of each scaler's working set.
            self.imputer_ = ColumnMedianImputer(input_columns=self.numeric).fit(X)
            self.num_width_ = len(self.imputer_.output_columns_)
            for start in range(0, self.num_width_, self.scale_width):
                stop = min(start + self.scale_width, self.num_width_)
                block = self.imputer_.columns(X, start, stop)
                self.scalers_.append((start, stop, StandardScaler(copy=False).fit(block)))
                del block
        if self.categorical:
            self.categories_ = make_pipeline(
                SimpleImputer(strategy="constant", fill_value=-1),
                OneHotEncoder(handle_unknown="ignore"),
            ).fit(X[self.categorical])
            self.cat_width_ = sum(len(c) for c in self.categories_[-1].categories_)
        self.width_ = self.num_width_ + self.cat_width_
        if not self.width_:
            raise ValueError("Logistic Regression has no usable features")
        # On fit each categorical feature contributes one entry per row.
        # ColumnTransformer counts every entry of its dense numerical block.
        density = (self.num_width_ + len(self.categorical)) / self.width_
        self.sparse_output_ = self.cat_width_ > 0 and density < 0.3
        self.dtype_ = np.dtype("float64" if self.categorical else X[self.numeric[0]].dtype)
        return self

    def _blocks(self, X):
        for start in range(0, len(X), self.batch_rows):
            rows = slice(start, min(start + self.batch_rows, len(X)))
            num = np.empty((rows.stop - rows.start, self.num_width_), dtype=self.dtype_)
            for left, right, scaler in self.scalers_:
                num[:, left:right] = scaler.transform(self.imputer_.columns(X, left, right, rows))
            cat = (
                self.categories_.transform(X.iloc[rows][self.categorical])
                if self.categorical
                else None
            )
            yield rows, num, cat

    def transform(self, X):
        n = len(X)
        if not self.sparse_output_:
            out = np.empty((n, self.width_), dtype=self.dtype_)
            for rows, num, cat in self._blocks(X):
                out[rows, : self.num_width_] = num
                if cat is not None:
                    out[rows, self.num_width_ :] = cat.toarray()
            return out
        # The upper bound includes all numeric entries and one category per field.
        # No global COO array or extra CSR copy is needed.
        upper = n * (self.num_width_ + len(self.categorical))
        index_dtype = np.int32 if max(upper, self.width_) <= np.iinfo(np.int32).max else np.int64
        data = np.empty(upper, dtype=self.dtype_)
        indices = np.empty(upper, dtype=index_dtype)
        indptr = np.empty(n + 1, dtype=index_dtype)
        indptr[0] = 0
        used = 0
        for rows, num, cat in self._blocks(X):
            block = sparse.hstack((sparse.csr_matrix(num), cat), format="csr")
            end = used + block.nnz
            data[used:end] = block.data
            indices[used:end] = block.indices
            indptr[rows.start + 1 : rows.stop + 1] = block.indptr[1:] + used
            used = end
        return sparse.csr_matrix((data[:used], indices[:used], indptr), shape=(n, self.width_))

    def get_feature_names_out(self, input_features=None):
        num = (
            []
            if self.imputer_ is None
            else [f"num__{name}" for name in self.imputer_.get_feature_names_out()]
        )
        cat = (
            []
            if not self.categorical
            else [
                f"cat__{name}" for name in self.categories_.get_feature_names_out(self.categorical)
            ]
        )
        return np.asarray(num + cat, dtype=object)


def fit_logistic(data, matrix, target, weights, iterations, seed, overrides):
    prep = LogisticDesign([c for c in data.columns if c not in data.categories], data.categories)
    logit = LogisticRegression(
        **({"max_iter": iterations, "C": 1, "random_state": seed} | overrides)
    )
    kwargs = {} if weights is None else {"logisticregression__sample_weight": weights}
    return make_pipeline(prep, logit).fit(matrix, target, **kwargs)
