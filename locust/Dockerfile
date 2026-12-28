FROM locustio/locust:2.32.6

USER root
RUN mkdir -p /mnt/locust /mnt/results && chown -R locust:locust /mnt/locust /mnt/results
COPY --chown=locust:locust locustfile.py /mnt/locust/locustfile.py
USER locust
