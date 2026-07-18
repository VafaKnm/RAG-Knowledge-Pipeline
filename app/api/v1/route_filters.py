from fastapi import APIRouter
from fastapi.routing import APIRoute


def _is_excluded(path: str, *, exclude_paths: tuple[str, ...], exclude_prefixes: tuple[str, ...]) -> bool:
    if path in exclude_paths:
        return True

    return any(path.startswith(prefix) for prefix in exclude_prefixes)


def build_filtered_router(
    source_router: APIRouter,
    *,
    include_prefixes: tuple[str, ...],
    exclude_paths: tuple[str, ...] = (),
    exclude_prefixes: tuple[str, ...] = (),
) -> APIRouter:
    router = APIRouter()

    for route in source_router.routes:
        path = getattr(route, "path", "") or ""

        if _is_excluded(path, exclude_paths=exclude_paths, exclude_prefixes=exclude_prefixes):
            continue

        if any(path.startswith(prefix) for prefix in include_prefixes):
            router.routes.append(route)

    return router


def build_alias_router(
    source_router: APIRouter,
    *,
    path_replacements: tuple[tuple[str, str], ...],
    exclude_paths: tuple[str, ...] = (),
    exclude_prefixes: tuple[str, ...] = (),
) -> APIRouter:
    router = APIRouter()

    for route in source_router.routes:
        if not isinstance(route, APIRoute):
            continue

        old_path = route.path

        if _is_excluded(old_path, exclude_paths=exclude_paths, exclude_prefixes=exclude_prefixes):
            continue

        new_path = None

        for old_prefix, new_prefix in path_replacements:
            if old_path.startswith(old_prefix):
                new_path = old_path.replace(old_prefix, new_prefix, 1)
                break

        if not new_path:
            continue

        methods = sorted(route.methods or [])
        methods = [method for method in methods if method not in {"HEAD", "OPTIONS"}]

        alias_name = f"{route.name}_data_pipeline_alias"
        alias_operation_id = None

        if route.operation_id:
            alias_operation_id = f"{route.operation_id}_data_pipeline_alias"

        router.add_api_route(
            path=new_path,
            endpoint=route.endpoint,
            methods=methods,
            response_model=route.response_model,
            status_code=route.status_code,
            tags=route.tags,
            dependencies=route.dependencies,
            summary=route.summary,
            description=route.description,
            response_description=route.response_description,
            responses=route.responses,
            deprecated=route.deprecated,
            name=alias_name,
            operation_id=alias_operation_id,
            response_class=route.response_class,
            callbacks=route.callbacks,
            openapi_extra=route.openapi_extra,
            include_in_schema=route.include_in_schema,
            response_model_include=route.response_model_include,
            response_model_exclude=route.response_model_exclude,
            response_model_by_alias=route.response_model_by_alias,
            response_model_exclude_unset=route.response_model_exclude_unset,
            response_model_exclude_defaults=route.response_model_exclude_defaults,
            response_model_exclude_none=route.response_model_exclude_none,
        )

    return router
