#import basic python libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels import robust


#Загрузка датасета
df=pd.read_csv('Automobile.csv', sep = ',')
pd.set_option('display.max_columns', None)



print("\nОтображение количества строк и столбцов в файле\n",df.shape,'\n')

print("\nОтображение информации по датасету\n",df.info(),'\n')


#Проверка на пропуски
missing_values = df.isnull().sum()
print("\nПроверка на пропуски в столбцах:\n", missing_values[missing_values > 0], "\n")

# Проверка на дубликаты
duplicates = df.duplicated().sum()
print("\nКоличество дубликатов в датасете:\n", duplicates, "\n")

print("\nОтображение первых 5 строк датафрейма\n",df.head(5), "\n")


#Заполним недостающие значения
df['horsepower'].fillna(df['horsepower'].median(), inplace = True)
print("\nОтображение информации по датасету после заполнения\n",df.info(),'\n')


# Описательная статистика числовых переменных
description = df.describe()
description.loc['Дисперсия'] =df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].var(0)  # Дисперсия
description.loc['мода'] =  df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].mode().iloc[0]  # Добавляем моду
description.loc['эксцесс'] =  df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].apply(stats.kurtosis)  # Добавляем эксцесс
description.loc['размах'] =  df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].max() - df.min()  # размах
description.loc['межквартильный размах'] =  df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].quantile(0.75) -  df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].quantile(0.25)  # Межквартильный размах
description.loc['Среднее абсолютное отклонение'] =  df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].apply(robust.mad)
description.loc['Медиана'] =  df[['mpg','cylinders','displacement', 'horsepower', 'weight', 'acceleration', 'model_year']].median()
print("\nОтображение описательной статистики для числовых столбцов датафрейма\n\n",description,'\n')


# Описательная статистика категориальных переменных

# Мода для Name
name_mode = df['name'].mode()[0]
# Мода  для origin
origin_mode = df['origin'].mode()[0]
print("Описательная статистика категориальных переменных:")
print(f"Name - Мода: {name_mode}")
print(f"Origin - Мода: {origin_mode}")







# Одномерный описательный анализ числовых переменных в виде графиков
for column in df.columns:
    if df[column].dtype != 'object':
        plt.figure(figsize=(10, 6))
        plt.subplot(1, 2, 1)
        sns.histplot(data=df, x=column, kde=True)
        plt.xlabel(column)
        plt.ylabel('Частота')
        plt.title(f'Рапсределение {column}')
        plt.subplot(1, 2, 2)
        sns.boxplot(data=df, y=column)
        plt.ylabel(column)
        plt.title(f'Box Plot of {column}')
        plt.tight_layout()
        plt.show()

#Одномерный описательный анализ категориальных переменных

# Получаем 20 самых популярных названий автомобилей
top_20_names = df['name'].value_counts().nlargest(20).index

# Фильтруем DataFrame для получения только нужных названий
filtered_df = df[df['name'].isin(top_20_names)]

# Создание графика для Name
plt.figure(figsize=(12, 8))
sns.countplot(y='name', data=filtered_df, order=top_20_names)
plt.title('Количество автомобилей по названиям (топ 20)')
plt.xlabel('Количество')
plt.ylabel('Название автомобиля')
plt.show()


# Создание графика для Origin
plt.figure(figsize=(8, 6))
sns.countplot(x='origin', data=df, palette='flare')
plt.title('Количество автомобилей по странам происхождения')
plt.xlabel('Страна происхождения')
plt.ylabel('Количество')
plt.show()





## Разведочный двумерный анализ данных


# Определение числовых атрибутов
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

# Словарь для хранения выбросов
outliers_dict = {}

# Поиск выбросов по методу IQR
for column in numeric_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Находим выбросы
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)][column]

    if not outliers.empty:
        outliers_dict[column] = outliers.tolist()

# Выводим результаты
for column, outliers in outliers_dict.items():
    print(f"Столбец: {column}, Выбросы: {outliers}")


#Заменим выбросы на медианные значения
for column in outliers_dict.keys():
    median_value = df[column].median()
    df[column] = df[column].where(~df[column].isin(outliers_dict[column]), median_value)


# Выбор только числовых столбцов
numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns
# Вычисление корреляции только для числовых переменных
correlation_matrix = df[numerical_columns].corr()

# Построение тепловой карты
plt.figure(figsize=(10, 6))
sns.heatmap(correlation_matrix, annot=True)
plt.title('Корреляция между числовыми переменными')
plt.xticks(rotation=45)
plt.show()




# Графический двумерный анализ scatter
lm_pairs = [
    ('displacement', 'mpg'),
    ('horsepower', 'mpg'),
    ('weight', 'mpg'),
    ('acceleration', 'mpg'),
    ('displacement', 'horsepower'),
    ('displacement', 'weight'),
    ('displacement', 'acceleration'),
    ('horsepower', 'weight'),
    ('horsepower', 'acceleration')
]

for x, y in lm_pairs:
    plt.figure(figsize=(10, 6))  # Размер графика
    sns.scatterplot(data=df, x=x, y=y, hue='origin')

    # Вычисление коэффициентов линейной регрессии
    m, b = np.polyfit(df[x], df[y], 1)  # m - наклон, b - пересечение с осью Y
    plt.plot(df[x], m * df[x] + b, color='red')  # Идеальная красная прямая

    # Вывод уравнения на график
    plt.text(0.5, 0.9, f'y = {m:.2f}x + {b:.2f}', transform=plt.gca().transAxes, fontsize=14, color='red', ha='center')

    plt.title(f'{y} vs. {x}', fontsize=20)
    plt.xlabel(x, fontsize=14)
    plt.ylabel(y, fontsize=14)
    plt.grid()
    plt.legend()
    plt.show()  # Отображение графика


# Графический двумерный анализ boxplot
box_pairs = [
    ('cylinders', 'displacement', 'teal'),
    ('cylinders', 'horsepower', 'red'),
    ('cylinders', 'weight', 'green'),
    ('cylinders', 'acceleration', 'purple'),
    ('cylinders', 'model_year', 'orange'),
    ('model_year', 'displacement', 'blue'),
    ('origin', 'displacement', 'gray'),
    ('model_year', 'horsepower', 'yellow'),
    ('origin', 'horsepower', '#a11083'),
    ('model_year', 'weight', '#57b4d9'),

]

for i, (x, y, color) in enumerate(box_pairs, 1):
    plt.figure(figsize=(16, 10))  # Создаем новое полотно для каждого графика
    plt.suptitle('Box Plot: ' + f'{y} vs. {x}', fontsize=25, fontweight='bold', y=0.98)

    sns.boxplot(data=df, x=x, y=y, color=color)
    plt.title(f'{y} vs. {x}')
    plt.grid()

    plt.tight_layout(pad=5)
    plt.show()  # Отображаем график



### Модель линейной регрессии

X = df.drop(columns=["name","mpg","model_year","origin"],axis=1).values
y = df['mpg']
feature_names = ['cylinders','displacement','horsepower','weight','acceleration']



from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

lr = LinearRegression()
#Split the data 70% for training and 30% for testing
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=120)

lr.fit(X_train,y_train)

y_pred = lr.predict(X_test)



# Среднеквадратичная ошибка (MSE)
mse = mean_squared_error(y_test, y_pred)

# Корень из среднеквадратичной ошибки (RMSE)
rmse = np.sqrt(mse)

# Среднеквадратичная ошибка в процентах (MSPE)
mspe = (mse / np.mean(y_test)) * 100

# Средняя абсолютная ошибка (MAE)
mae = mean_absolute_error(y_test, y_pred)

# Средняя абсолютная ошибка в процентах (MAPE)
mape = (mae / np.mean(y_test)) * 100

# Симметричная средняя абсолютная процентная ошибка (SMAPE)
smape = 100 * np.mean(2 * np.abs(y_pred - y_test) / (np.abs(y_pred) + np.abs(y_test)))

# Средняя абсолютная масштабированная ошибка (MASE)
mase = mae / np.mean(np.abs(np.diff(y_test)))

# Средняя относительная ошибка (MRE)
mre = np.mean((y_test - y_pred) / y_test) * 100

# Среднеквадратичная логарифмическая ошибка (RMSLE)
rmsle = np.sqrt(mean_squared_error(np.log1p(y_test), np.log1p(y_pred)))

# Коэффициент детерминации (R²)
r2 = r2_score(y_test, y_pred)

# Скорректированный коэффициент детерминации
n = X_test.shape[0]  # Количество наблюдений
p = X_test.shape[1]  # Количество признаков
adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

# Вывод результатов
print(f'MSE: {mse}')
print(f'RMSE: {rmse}')
print(f'MSPE: {mspe}')
print(f'MAE: {mae}')
print(f'MAPE: {mape}')
print(f'SMAPE: {smape}')
print(f'MASE: {mase}')
print(f'MRE: {mre}')
print(f'RMSLE: {rmsle}')
print(f'R²: {r2}')
print(f'Скорректированный R²: {adjusted_r2}')


# Визуализация результатов
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue', label='Предсказанные значения')
plt.plot(y_test, y_test, color='red', linewidth=2, label='Линия идеального соответствия')

# Вычисление коэффициентов линейной регрессии
m = lr.coef_[0]  # Наклон
b = lr.intercept_  # Пересечение с осью Y

# Вывод уравнения на график
plt.text(0.5, 0.9, f'y = {m:.2f}x + {b:.2f}', transform=plt.gca().transAxes, fontsize=14, color='red', ha='center')

plt.title('Сравнение предсказанных и фактических значений', fontsize=20)
plt.xlabel('Фактические значения MPG', fontsize=14)
plt.ylabel('Предсказанные значения MPG', fontsize=14)
plt.legend()
plt.grid()
plt.show()