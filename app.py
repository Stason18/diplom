import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

st.title("Аналіз соціологічних опитувань на основі ML")

# Завантаження даних
uploaded_file = st.file_uploader("Завантаж файл CSV з даними опитування", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("Початкові дані")
    st.dataframe(data.head())
    
    # Обробка пропусків
    data = data.dropna()
    
    # Видаляємо колонку ID, якщо вона є, бо вона заважає аналізу
    if 'ID' in data.columns:
        data = data.drop(columns=['ID'])
    if 'id' in data.columns:
        data = data.drop(columns=['id'])
        
    # Вибір цільової змінної
    target_column = st.selectbox("Оберіть цільову змінну (що прогнозуємо)", data.columns)
    
    # Кодування категоріальних змінних (перетворюємо текст на числа)
    label_encoders = {}
    for col in data.columns:
        # Перевіряємо, чи є в колонці текст (тип object або string)
        if data[col].dtype == 'object' or isinstance(data[col].iloc[0], str):
            le = LabelEncoder()
            # Примусово перетворюємо все в рядочки перед кодуванням, щоб уникнути збоїв типу
            data[col] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le
            
    X = data.drop(columns=[target_column])
    y = data[target_column]
    
    if st.button("Запустити аналіз машинного навчання"):
        # Переконуємося, що в X залишилися тільки числові типи даних
        X = X.apply(pd.to_numeric, errors='coerce')
        X = X.dropna() # про всяк випадок видаляємо біті рядки
        y = y.loc[X.index] # синхронізуємо цільову змінну
        
        # Нормалізація
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Розбиття даних
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Модель
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Прогноз
        y_pred = model.predict(X_test)
        
        # Результати
        accuracy = accuracy_score(y_test, y_pred)
        st.subheader("Результати моделі")
        st.write(f"**Точність моделі (Accuracy):** {accuracy:.2f}")
        
        st.text("Звіт класифікації:")
        st.text(classification_report(y_test, y_pred))
        
        # Важливість ознак
        importances = model.feature_importances_
        feature_names = X.columns
        importance_df = pd.DataFrame({
            "Ознака": feature_names,
            "Важливість": importances
        }).sort_values(by="Важливість", ascending=False)
        
        st.subheader("Важливість ознак (Які питання найбільше вплинули на результат)")
        st.bar_chart(importance_df.set_index("Ознака"))
