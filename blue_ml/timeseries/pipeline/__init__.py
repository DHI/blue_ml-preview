from ._pipeline import BluePipeline

read = BluePipeline.read  # Make accessible from pipeline.read()


__all__ = [
    "read",
    "BluePipeline",
]
