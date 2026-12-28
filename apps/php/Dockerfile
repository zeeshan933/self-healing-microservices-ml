FROM php:8.3.17-cli-alpine

WORKDIR /app

COPY index.php fault_worker.php ./

EXPOSE 8080

CMD ["php", "-S", "0.0.0.0:8080", "/app/index.php"]
