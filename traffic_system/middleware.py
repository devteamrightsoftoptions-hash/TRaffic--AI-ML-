from django.utils.cache import patch_cache_control


class NoCacheDynamicPagesMiddleware:
    """
    Prevent browsers from caching authenticated dynamic pages so old admin/user
    records do not linger after resets or status updates.
    """

    PATH_PREFIXES = (
        "/admin-panel/",
        "/user/",
        "/detection/",
        "/challans/",
        "/analytics/",
    )

    EXACT_PATHS = (
        "/accounts/login/",
        "/accounts/register/",
    )

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.get_response(request)

        if request.method != "GET":
            return response

        if self._should_disable_cache(request.path):
            patch_cache_control(
                response,
                no_cache=True,
                no_store=True,
                must_revalidate=True,
                max_age=0,
                private=True,
            )
            response["Pragma"] = "no-cache"
            response["Expires"] = "0"

        return response

    def _should_disable_cache(self, path):
        return path in self.EXACT_PATHS or path.startswith(self.PATH_PREFIXES)
