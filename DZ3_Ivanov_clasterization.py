import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler  # Импортируем StandardScaler для масштабирования


# Загрузка датасета
df = pd.read_csv('penguins.csv', sep=',')
pd.set_option('display.max_columns', None)

print("\nОтображение количества строк и столбцов в файле\n", df.shape, '\n')
print("\nОтображение информации по датасету\n", df.info(), '\n')

#Проверка на пропуски
missing_values = df.isnull().sum()1
print("\nПроверка на пропуски в столбцах:\n", missing_values[missing_values > 0], "\n")

# Проверка на дубликаты
duplicates = df.duplicated().sum()
print("\nКоличество дубликатов в датасете:\n", duplicates, "\n")

print("\nОтображение первых 5 строк датафрейма\n",df.head(5), "\n")

df.boxplot()
plt.title('проверка на выбросы boxplot')
plt.show()


penguins_df = df.dropna()
print(penguins_df[penguins_df["flipper_length_mm"] > 4000])
print(penguins_df[penguins_df["flipper_length_mm"] < 0])
penguins_clean = penguins_df.drop([9, 14])

print(penguins_clean.info())

penguins_clean = pd.get_dummies(penguins_clean)

penguins_clean = penguins_clean.drop('sex_.',axis=1)


scaler = StandardScaler()
X = scaler.fit_transform(penguins_clean)
penguins_preprocessed = pd.DataFrame(data=X, columns=penguins_clean.columns)



from sklearn.decomposition import PCA

# Создаем объект PCA с большим количеством компонентов.
pca = PCA(n_components=penguins_preprocessed.shape[1])

# обучаем PCA объект на данных
pca.fit(penguins_preprocessed)

# Объясненный коэффициент дисперсии
explained_variance = pca.explained_variance_ratio_

# График объясненного коэффициента дисперсии
plt.plot(explained_variance)
plt.xlabel('Число компонент')
plt.ylabel('Объясненный коэффициент дисперсии')
plt.grid(True)
plt.show()



## Метод локтя
pca = PCA(n_components=2)
PCA_penguin = pca.fit_transform(penguins_preprocessed)


wcss = []
for k in range(1, 10):
    kmeans = KMeans(n_clusters=k,n_init='auto',random_state=42).fit(PCA_penguin)
    wcss.append(kmeans.inertia_)
plt.plot(range(1, 10), wcss, marker="*")
plt.xlabel("Число кластеров")
plt.ylabel("wcss")
plt.title("Метод локтя")
plt.show()

## Метод k-means
kmeans = KMeans(n_clusters = 4, init = 'k-means++', random_state = 42)
y_kmeans = kmeans.fit_predict(X)

plt.scatter(PCA_penguin[:, 0], PCA_penguin[:, 1], c=kmeans.labels_, cmap="viridis")
plt.xlabel("Первая главная компонента")
plt.ylabel("Первая вторая компонента")
plt.title(f"K-means Clustering (K={4})")
plt.grid(True)
plt.show()




from sklearn.cluster import DBSCAN

# Определение параметров DBSCAN (при необходимости отрегулировать eps и min_samples)
eps = 1  # Максимальное расстояние между точками, которые будут считаться основными
min_samples = 5  # Минимальное количество точек для формирования кластера

# Создание модели DBSCAN
dbscan = DBSCAN(eps=eps, min_samples=min_samples)



# обучение DBSCAN модели на PCA-transformed данных
dbscan.fit(PCA_penguin)


# Получаем метки кластера
cluster_labels = dbscan.labels_

# Отрисовка кластеризации DBSCAN
plt.scatter(PCA_penguin[:, 0], PCA_penguin[:, 1], c=cluster_labels, cmap="viridis")  # Use PCA components for x and y
plt.title('DBSCAN Clusters (PCA)')
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')
plt.grid(True)
plt.show()



from sklearn.cluster import MeanShift

# Создаем модель Mean Shift
mean_shift = MeanShift()

# Подгоняем модель Mean Shift к данным, преобразованным с помощью PCA
mean_shift.fit(PCA_penguin)

# Получаем метки кластеров
mean_shift_labels = mean_shift.labels_

# Визуализируем кластеры
plt.scatter(PCA_penguin[:, 0], PCA_penguin[:, 1], c=mean_shift_labels, cmap="plasma")  # Используем компоненты PCA для осей x и y
plt.title('Кластеры Mean Shift (PCA)')
plt.xlabel('Первая главная компонента')
plt.ylabel('Вторая главная компонента')
plt.grid(True)
plt.show()