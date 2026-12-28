import os
from locust import HttpUser, between, task

TARGET_STACK = os.getenv("TARGET_STACK", "all").strip().lower()

STACK_URLS = {
    "node": "http://app-node:3000",
    "python": "http://app-python:8000",
    "php": "http://app-php:8080",
}


class NormalTrafficUser(HttpUser):
    wait_time = between(0.5, 1.5)

    def _targets(self):
        if TARGET_STACK in STACK_URLS:
            return [(TARGET_STACK, STACK_URLS[TARGET_STACK])]
        return list(STACK_URLS.items())

    @task(4)
    def hit_work(self):
        for name, base in self._targets():
            self.client.get(f"{base}/work", name=f"app-{name} /work")

    @task(1)
    def hit_health(self):
        for name, base in self._targets():
            self.client.get(f"{base}/health", name=f"app-{name} /health")
