"""One serializable contract shared by the host, workers and LLM."""
import copy
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra='forbid')
    target: str
    id_columns: list[str]
    features: list[str] = Field(min_length=1)
    categories: list[str]
    task_type: Literal['classification', 'regression']
    metric: Literal['rmse', 'mae', 'r2', 'macro_f1', 'weighted_f1', 'f1', 'accuracy', 'roc_auc', 'log_loss']
    classes: list
    positive_class: object = None
    positive_class_source: str = 'sorted_default'

    @model_validator(mode='after')
    def consistent(self):
        if self.target in self.features or set(self.id_columns) & set(self.features):
            raise ValueError('Target/ID не могут быть признаками')
        if not set(self.categories).issubset(self.features):
            raise ValueError('Категории вне схемы признаков')
        if (self.metric in {'rmse', 'mae', 'r2'}) != (self.task_type == 'regression'):
            raise ValueError('Метрика не соответствует типу задачи')
        if self.metric in {'f1', 'roc_auc', 'log_loss'} and (len(self.classes) != 2 or self.positive_class not in self.classes):
            raise ValueError('Бинарной метрике необходим positive_class из двух классов')
        return self


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["drop", "log1p", "missing_flags", "frequency", "ratio", "row_stats", "target_encode", "target_lag"]
    cols: list[str] = Field(min_length=1, max_length=64)
    smoothing: float = Field(default=20., ge=1, le=10000)
    lag: int = Field(default=1, ge=1, le=4)

    @model_validator(mode="after")
    def arity(self):
        if len(set(self.cols)) != len(self.cols):
            raise ValueError("Повтор столбца в операции")
        if self.op == "ratio" and len(self.cols) != 2:
            raise ValueError("ratio требует два столбца")
        return self


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    family: Literal["catboost", "lightgbm", "extra_trees", "linear"]
    params: dict = Field(default_factory=dict)
    features: Literal["raw", "numeric", "generated"] = "raw"
    feature_code: str = Field(default="", max_length=10000)
    operations: list[Operation] = Field(default_factory=list, max_length=16)
    decision: Literal["default", "macro_calibrated"] = "default"
    target_transform: Literal["none", "log1p", "sqrt", "gamma"] = "none"
    offset: Literal["none", "lag"] = "none"
    early_stopping_rounds: int = Field(default=80, ge=10, le=400)
    hypothesis: str = Field(default="Проверяемая конфигурация", max_length=2000)
    rationale: str = Field(default="", max_length=4000)


def normalize(candidate, best=None):
    candidate = copy.deepcopy(candidate)
    candidate.pop("action", None)
    extends = candidate.pop("extends_best", False)
    removals = [Operation.model_validate(op).model_dump() for op in candidate.pop("remove_operations", [])]
    if extends:
        if best is None:
            raise ValueError("Нет лидера для extends_best")
        base = copy.deepcopy(best)
        base["params"] = {**base.get("params", {}), **candidate.pop("params", {})} if candidate.get("family", base["family"]) == base["family"] else candidate.pop("params", {})
        base["operations"] = [op for op in base.get("operations", []) if op not in removals] + candidate.pop("operations", [])
        base.update(candidate)
        candidate = base
    unique = {}
    for op in candidate.get("operations", []):
        normalized = Operation.model_validate(op).model_dump()
        unique[json.dumps(normalized, sort_keys=True)] = normalized
    candidate["operations"] = list(unique.values())
    return Experiment.model_validate(candidate).model_dump()


def configuration(candidate):
    result = {k: v for k, v in normalize(candidate).items() if k not in {"hypothesis", "rationale"}}
    defaults = {
        "lightgbm": {"n_estimators": 2400, "learning_rate": .04, "num_leaves": 31, "reg_lambda": 2,
                     "colsample_bytree": 1., "min_child_samples": 20},
        "catboost": {"iterations": 1800, "depth": 6, "learning_rate": .05, "l2_leaf_reg": 5},
        "extra_trees": {"n_estimators": 220, "min_samples_leaf": 2, "max_features": .9},
        "linear": {},
    }
    result["params"] = {**defaults[result["family"]], **result["params"]}
    return result
