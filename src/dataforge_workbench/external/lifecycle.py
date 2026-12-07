from dataclasses import replace

from dataforge_workbench.domain.external_job import ExternalJob, ExternalJobState

_ALLOWED_TRANSITIONS = {
    ExternalJobState.PREPARED: {
        ExternalJobState.PENDING,
        ExternalJobState.READY,
        ExternalJobState.FAILED,
    },
    ExternalJobState.PENDING: {
        ExternalJobState.PARTIAL,
        ExternalJobState.READY,
        ExternalJobState.FAILED,
    },
    ExternalJobState.PARTIAL: {
        ExternalJobState.PARTIAL,
        ExternalJobState.READY,
        ExternalJobState.FAILED,
    },
    ExternalJobState.READY: {
        ExternalJobState.IMPORTED,
        ExternalJobState.INVALID,
    },
    ExternalJobState.IMPORTED: set(),
    ExternalJobState.INVALID: set(),
    ExternalJobState.FAILED: set(),
}


def transition(job: ExternalJob, target: ExternalJobState) -> ExternalJob:
    if target == job.status:
        return job
    if target not in _ALLOWED_TRANSITIONS[job.status]:
        raise ValueError(f"illegal ExternalJob transition: {job.status} -> {target}")
    return replace(job, status=target)
