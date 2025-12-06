@echo off

echo Starting Containers...
docker-compose up -d --build
timeout /t 2 /nobreak >nul

echo Uploading Raw Data to HDFS...
docker exec namenode hdfs dfs -mkdir -p /user/root/input
docker exec namenode hdfs dfs -put -f /input_data/emails.csv /user/root/input/

echo Running Spark Processing...
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark/scripts/hadoop_spark.py

echo Running RAG Ingestion...
docker exec rag-app python -u /app/scripts/rag.py
pause