export AIRFLOW_HOME="$HOME/churn-mlops/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$HOME/churn-mlops/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
# permet aux tâches de faire "from src.pipeline import nettoyer"
export PYTHONPATH="$HOME/churn-mlops:$PYTHONPATH"
