"""Errores del dominio. Se lanzan siempre de forma explícita: nunca se rellena,
trunca ni ignora un dato inválido en silencio."""


class SenasError(Exception):
    """Base de todos los errores del proyecto."""


class FeatureError(SenasError):
    """Landmarks con forma, valores o geometría inválidos."""


class DatasetError(SenasError):
    """Archivo de datos fuera de esquema o con registros corruptos."""


class ModelCompatibilityError(SenasError):
    """El modelo no coincide con la versión de features, dimensión o formato esperados."""
