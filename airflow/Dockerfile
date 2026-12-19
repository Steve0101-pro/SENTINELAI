FROM apache/airflow:2.10.5-python3.12

USER root
WORKDIR /opt/sentinelai
COPY airflow/requirements.txt /opt/airflow/requirements.txt
RUN pip install --no-cache-dir -r /opt/airflow/requirements.txt && pip check
COPY ml ./ml
COPY scripts ./scripts
COPY ml ./ml
COPY scripts ./scripts
USER airflow
