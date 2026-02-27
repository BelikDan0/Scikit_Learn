import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# 1. Загружаем
df = pd.read_csv('Hyderabad.csv')

# 2. РАДИКАЛЬНАЯ ЧИСТКА
# Сначала заменим все 9 на "пустоту" (NaN), а потом удалим все строки с пустотами
df_clean = df.replace(9, np.nan).dropna()

print(f"После чистки осталось {len(df_clean)} строк из {len(df)}")

# 2. ПРЕВРАЩАЕМ ЛОКАЦИИ В ЧИСЛА (Categorical codes)
# Это позволит лесу знать, в каком районе дом, не раздувая таблицу
df_clean['Location'] = df_clean['Location'].astype('category').cat.codes

X = df_clean.drop(['Price'], axis=1) # Теперь Location ОСТАЕТСЯ в X
y = df_clean['Price']

poly=PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_poly)





# 4. ОБУЧЕНИЕ
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# 5. ПРОВЕРКА
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print(f"RMSE Случайного Леса: {round(rmse, 2)} рупий")

# Сравнение
comparison = pd.DataFrame({'Реальность': y_test.values[:10], 'Прогноз': predictions[:10]})
comparison['Ошибка'] = comparison['Реальность'] - comparison['Прогноз']
print("\n--- СРАВНЕНИЕ (Первые 5 домов) ---")
print(comparison)