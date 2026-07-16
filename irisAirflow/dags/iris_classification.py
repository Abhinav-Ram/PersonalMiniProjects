from datetime import datetime
from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
import pandas as pd
import math
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def train_iris_model_1(**context):
    iris = load_iris()

    iris_data = pd.DataFrame(
        iris.data,
        columns=[
            'sepal_length',
            'sepal_width',
            'petal_length',
            'petal_width'
        ]
    )

    iris_data['class'] = iris.target

    df_dict = iris_data.to_dict(orient='records')

    context['ti'].xcom_push(
        key='iris',
        value=df_dict
    )

def train_iris_model_2(**context):
    # Your code for training and evaluating the Iris model with KNN algorithm (DAG 2)
    # xcom_pull will help you to get df_dict variable from train_iris_model_1 function
    iris_dict = context['ti'].xcom_pull(
        task_ids='train_iris_classification_model_1',
        key='iris'
    )
    print("XCOM VALUE:", iris_dict)
    print("XCOM TYPE:", type(iris_dict))
    print("XCOM LENGTH:", len(iris_dict) if iris_dict else "EMPTY")
    iris_data= pd.DataFrame(iris_dict)

    print(iris_data.columns.tolist())
    # Split train test data
    # X = iris_data.iloc[:, :-1].values
    # y = iris_data.iloc[:, -1].values
    X = iris_data[
        ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    ].values

    y = iris_data['class'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Convert into list
    X_train=X_train.tolist()
    y_train=y_train.tolist()
    X_test=X_test.tolist()
    y_test=y_test.tolist()
    # convert into Dictionary for passing into another function using xcom_push method
    X_train={'X_train': X_train}
    y_train={'y_train': y_train}
    X_test={'X_test': X_test}
    y_test={'y_test': y_test}
    # Push variables using xcom_push method to access in train_iris_model_3 function
    context['ti'].xcom_push(key='X_train', value=X_train)
    context['ti'].xcom_push(key='y_train', value=y_train)
    context['ti'].xcom_push(key='X_test', value=X_test)
    context['ti'].xcom_push(key='y_test', value=y_test)
    pass


def train_iris_model_3(**context):
    # Your code for training and evaluating the Iris model with KNN algorithm (DAG 3)
    X_train = context['ti'].xcom_pull(
        task_ids='train_iris_classification_model_2',
        key='X_train'
    )

    y_train = context['ti'].xcom_pull(
        task_ids='train_iris_classification_model_2',
        key='y_train'
    )

    X_test = context['ti'].xcom_pull(
        task_ids='train_iris_classification_model_2',
        key='X_test'
    )

    y_test = context['ti'].xcom_pull(
        task_ids='train_iris_classification_model_2',
        key='y_test'
    )
    # Convert Dict into numpy array to apply KNN Algorithm
    X_train = np.array(X_train['X_train'])
    y_train = np.array(y_train['y_train'])
    X_test = np.array(X_test['X_test'])
    y_test = np.array(y_test['y_test'])
    predictions = []
    # KNN Algorithm
    for i in range(len(X_test)):
        distances = []
        for j in range(len(X_train)):
            dist = math.sqrt(sum([(a - b)**2 for a, b in zip(X_test[i], X_train[j])]))
            distances.append((dist, y_train[j]))
        distances.sort(key=lambda x: x[0])
        neighbors = distances[:3]
        classes = [neighbor[1] for neighbor in neighbors]
        # Predict Classes
        prediction = max(set(classes), key=classes.count)
        predictions.append(prediction)
    # Calculate the Accuracy
    accuracy = sum([1 for i in range(len(y_test)) if y_test[i] == predictions[i]]) / float(len(y_test))
    print(f"Accuracy: {accuracy}")


default_args = {
    'owner': 'airflow',
    'start_date': datetime(2026, 7, 16),
}
# Here we have created 1 main tag iris_classification_models and 3 tasks
with DAG('iris_classification_models', default_args=default_args, schedule=None) as dag:
    iris_classification_model_1 = PythonOperator(
        task_id='train_iris_classification_model_1',
        python_callable=train_iris_model_1,
    )
    iris_classification_model_2 = PythonOperator(
        task_id='train_iris_classification_model_2',
        python_callable=train_iris_model_2,
    )
    iris_classification_model_3 = PythonOperator(
        task_id='train_iris_classification_model_3',
        python_callable=train_iris_model_3,
    )
    iris_classification_model_1 >> iris_classification_model_2 >> iris_classification_model_3
