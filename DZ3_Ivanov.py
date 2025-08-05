import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Загрузка датасета
df = pd.read_csv('Cancer_Data.csv', sep=',')
pd.set_option('display.max_columns', None)
print("\nОтображение первых 5 строк датафрейма\n",df.head(5), "\n")

# Проверка на пропуски
missing_values = df.isnull().sum()
print("\nПроверка на пропуски в столбцах:\n", missing_values[missing_values > 0], "\n")

# Удаление ненужных столбцов
df.drop(["id", "Unnamed: 32"], axis=1, inplace=True)
M = df[df.diagnosis == "M"] #создаем новый DataFrame M, который содержит только те строки из df, где значение в столбце diagnosis равно "M"
B = df[df.diagnosis == "B"]

plt.scatter(M.radius_mean,M.texture_mean, color = "red", label = "Malignant", alpha = 0.3)
plt.scatter(B.radius_mean,B.texture_mean, color = "green", label = "Benign", alpha = 0.3)

plt.xlabel("radius_mean")
plt.ylabel("texture_mean")

plt.legend()
plt.show()


# Преобразование меток диагнозов
df.diagnosis = [1 if each == "M" else 0 for each in df.diagnosis]
y = df.diagnosis
x_data = df[['radius_mean', 'texture_mean']]




# Разделение данных на обучающую и тестовую выборки
x_train, x_test, y_train, y_test = train_test_split(x_data, y, test_size=0.2,random_state=55)

# Масштабирование данных
from sklearn.preprocessing import StandardScaler  # Импортируем StandardScaler для масштабирования
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Создание модели k-NN
knn = KNeighborsClassifier(n_neighbors=14, algorithm='auto', weights='distance', metric='euclidean')  # Выбор 5 ближайших соседей
knn.fit(x_train, y_train)  # Обучение модели

# Предсказание на тестовой выборке
y_pred = knn.predict(x_test)

# Оценка модели
print("Отчет о классификации:\n", classification_report(y_test, y_pred))

# Матрица классификации
plt.title('Матрица классификации KNN')
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d')
plt.ylabel('Действительные значения')
plt.xlabel('Предсказанные значения')
plt.show()



# Визуализация предсказаний модели KNN

X0 = np.linspace(x_data['radius_mean'].min()-1, x_data['radius_mean'].max()+1, 100)
X1 = np.linspace(x_data['texture_mean'].min()-1, x_data['texture_mean'].max()+1, 100)

X0_grid, X1_grid = np.meshgrid(X0, X1)
XX = np.array([X0_grid.ravel(), X1_grid.ravel()]).T

# Масштабируем сетку
XX_scaled = scaler.transform(XX)
Z = knn.predict(XX_scaled).reshape(X0_grid.shape)

plt.scatter(x_data['radius_mean'], x_data['texture_mean'], c=y, cmap='autumn', edgecolor='k', s=20)
plt.contourf(X0_grid, X1_grid, Z, cmap='autumn', alpha=0.2)

plt.xlabel('radius_mean')
plt.ylabel('texture_mean')
plt.title("Диаграмма рассеяния с областями классификации KNN")
plt.show()



##  подбор числа соседей



# Подбор числа соседей
k_range = np.arange(1, 16)
acc_scores = []

for k in k_range:
    knn_clf = KNeighborsClassifier(n_neighbors=k, algorithm='auto', weights='distance', metric='euclidean')
    knn_clf.fit(x_train, y_train)
    y_pred = knn_clf.predict(x_test)
    acc_scores.append(accuracy_score(y_test, y_pred))

plt.figure(figsize=(10, 6))
plt.plot(k_range, np.round(acc_scores, 2), marker='o')  # Округление значений точности
plt.title('Точность модели KNN в зависимости от числа соседей')
plt.xlabel('Число соседей (k)')
plt.ylabel('Точность')
plt.xticks(k_range)
plt.grid()
plt.gca().set_yticks(np.round(np.arange(0.88, 0.93, 0.01), 2))  # Округление значений на оси Y
plt.show()



from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
# Создание модели логистической регрессии
log_reg = LogisticRegression(multi_class='ovr', penalty='l2')
log_reg.fit(x_train, y_train)

# Предсказание на тестовой выборке
y_pred_log_reg = log_reg.predict(x_test)

# Оценка модели
print("Отчет о классификации для логистической регрессии:\n", classification_report(y_test, y_pred_log_reg))

# Матрица классификации
plt.title('Матрица классификации для логистической регрессии')
sns.heatmap(confusion_matrix(y_test, y_pred_log_reg), annot=True, fmt='d')
plt.ylabel('Действительные значения')
plt.xlabel('Предсказанные значения')
plt.show()


# Визуализация предсказаний логистической регрессии
X0 = np.linspace(x_data['radius_mean'].min()-1, x_data['radius_mean'].max()+1, 100)
X1 = np.linspace(x_data['texture_mean'].min()-1, x_data['texture_mean'].max()+1, 100)

X0_grid, X1_grid = np.meshgrid(X0, X1)
XX = np.array([X0_grid.ravel(), X1_grid.ravel()]).T

# Масштабируем сетку
XX_scaled = scaler.transform(XX)
Z_log_reg = log_reg.predict(XX_scaled).reshape(X0_grid.shape)

plt.scatter(x_data['radius_mean'], x_data['texture_mean'], c=y, cmap='autumn', edgecolor='k', s=20)
plt.contourf(X0_grid, X1_grid, Z_log_reg, cmap='autumn', alpha=0.2)

plt.xlabel('radius_mean')
plt.ylabel('texture_mean')
plt.title("Диаграмма рассеяния с областями классификации (логистическая регрессия)")
plt.show()




# Создание модели SVM (машины опорных векторов)
svm_model = SVC(probability=True, random_state=42, decision_function_shape='ovr',gamma='auto', kernel='rbf')  # Используем линейное ядро
svm_model.fit(x_train, y_train)

# Предсказание на тестовой выборке
y_pred_svm = svm_model.predict(x_test)

# Оценка модели
print("Отчет о классификации для SVM:\n", classification_report(y_test, y_pred_svm))

# Матрица классификации
plt.title('Матрица классификации для SVM')
sns.heatmap(confusion_matrix(y_test, y_pred_svm), annot=True, fmt='d')
plt.ylabel('Действительные значения')
plt.xlabel('Предсказанные значения')
plt.show()

# Визуализация предсказаний SVM
Z_svm = svm_model.predict(XX_scaled).reshape(X0_grid.shape)

plt.scatter(x_data['radius_mean'], x_data['texture_mean'], c=y, cmap='autumn', edgecolor='k', s=20)
plt.contourf(X0_grid, X1_grid, Z_svm, cmap='autumn', alpha=0.2)

plt.xlabel('radius_mean')
plt.ylabel('texture_mean')
plt.title("Диаграмма рассеяния с областями классификации (SVM)")
plt.show()





# Создание модели наивного байесовского классификатора
from sklearn.naive_bayes import GaussianNB

nb_classifier = GaussianNB(priors=None,var_smoothing=1e-09)
nb_classifier.fit(x_train, y_train)

# Предсказание на тестовой выборке
y_pred_nb = nb_classifier.predict(x_test)

# Оценка модели
print("Отчет о классификации для наивного байесовского классификатора:\n", classification_report(y_test, y_pred_nb))

# Матрица классификации
plt.title('Матрица классификации для наивного байесовского классификатора')
sns.heatmap(confusion_matrix(y_test, y_pred_nb), annot=True, fmt='d')
plt.ylabel('Действительные значения')
plt.xlabel('Предсказанные значения')
plt.show()

# Визуализация предсказаний наивного байесовского классификатора
X0 = np.linspace(x_data['radius_mean'].min()-1, x_data['radius_mean'].max()+1, 100)
X1 = np.linspace(x_data['texture_mean'].min()-1, x_data['texture_mean'].max()+1, 100)

X0_grid, X1_grid = np.meshgrid(X0, X1)
XX = np.array([X0_grid.ravel(), X1_grid.ravel()]).T

# Масштабируем сетку
XX_scaled = scaler.transform(XX)
Z_nb = nb_classifier.predict(XX_scaled).reshape(X0_grid.shape)

plt.scatter(x_data['radius_mean'], x_data['texture_mean'], c=y, cmap='autumn', edgecolor='k', s=20)
plt.contourf(X0_grid, X1_grid, Z_nb, cmap='autumn', alpha=0.2)

plt.xlabel('radius_mean')
plt.ylabel('texture_mean')
plt.title("Диаграмма рассеяния с областями классификации для наивного байесовского классификатора")
plt.show()






# Создание модели дерева решений

from sklearn.tree import DecisionTreeClassifier
dt_classifier = DecisionTreeClassifier(random_state=42,criterion='gini',max_depth=None, max_features=None, min_impurity_decrease=0.0)
dt_classifier.fit(x_train, y_train)

# Предсказание на тестовой выборке
y_pred_dt = dt_classifier.predict(x_test)

# Оценка модели
print("Отчет о классификации для дерева решений:\n", classification_report(y_test, y_pred_dt))

# Матрица классификации
plt.title('Матрица классификации для дерева решений')
sns.heatmap(confusion_matrix(y_test, y_pred_dt), annot=True, fmt='d')
plt.ylabel('Действительные значения')
plt.xlabel('Предсказанные значения')
plt.show()


# Визуализация предсказаний дерева решений
Z_dt = dt_classifier.predict(XX_scaled).reshape(X0_grid.shape)

plt.scatter(x_data['radius_mean'], x_data['texture_mean'], c=y, cmap='autumn', edgecolor='k', s=20)
plt.contourf(X0_grid, X1_grid, Z_dt, cmap='autumn', alpha=0.2)

plt.xlabel('radius_mean')
plt.ylabel('texture_mean')
plt.title("Диаграмма рассеяния с областями классификации для дерева решений")
plt.show()