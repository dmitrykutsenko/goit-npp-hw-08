from sklearn.datasets import load_iris
import numpy as np

# 1. Завантаження даних
iris = load_iris()

# Матриця ознак
X = iris.data

# Вектор міток класів
y = iris.target

# Імена класів
class_names = iris.target_names

# Імена ознак
feature_names = iris.feature_names

print("Форма X:", X.shape)
print("Форма y:", y.shape)
print("Класи:", class_names)
print("Ознаки:", feature_names)


from sklearn.model_selection import train_test_split

# 2. Поділ на тренувальні та тестові дані
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("Розмір X_train:", X_train.shape)
print("Розмір X_test:", X_test.shape)
print("Розмір y_train:", y_train.shape)
print("Розмір y_test:", y_test.shape)


# 3. Вибірка ознак окремо для кожного класу
X_train_0 = X_train[y_train == 0]
X_train_1 = X_train[y_train == 1]
X_train_2 = X_train[y_train == 2]

print("Форма X_train_0:", X_train_0.shape)
print("Форма X_train_1:", X_train_1.shape)
print("Форма X_train_2:", X_train_2.shape)


# 4. Обчислення коваріаційних матриць у Python через np.cov

# Коваріаційні матриці для кожного класу
cov_0 = np.cov(X_train_0, rowvar=False)
cov_1 = np.cov(X_train_1, rowvar=False)
cov_2 = np.cov(X_train_2, rowvar=False)

print("Коваріаційна матриця класу 0:\n", cov_0, "\n")
print("Коваріаційна матриця класу 1:\n", cov_1, "\n")
print("Коваріаційна матриця класу 2:\n", cov_2, "\n")


# 5. Обчислення обернених матриць
inv_cov_0 = np.linalg.inv(cov_0)
inv_cov_1 = np.linalg.inv(cov_1)
inv_cov_2 = np.linalg.inv(cov_2)

print("Обернена матриця класу 0:\n", inv_cov_0, "\n")
print("Обернена матриця класу 1:\n", inv_cov_1, "\n")
print("Обернена матриця класу 2:\n", inv_cov_2, "\n")

# Ще можна переконатися, що добуток матриці на її інверсію дає одиничну матрицю:
print(np.allclose(cov_0 @ inv_cov_0, np.eye(4)))
print(np.allclose(cov_1 @ inv_cov_1, np.eye(4)))
print(np.allclose(cov_2 @ inv_cov_2, np.eye(4)))


# 6. Апріорні ймовірності в QDA

# Кількість елементів кожного класу
n0 = len(X_train_0)
n1 = len(X_train_1)
n2 = len(X_train_2)

# Загальна кількість тренувальних зразків
n_total = len(X_train)

# Апріорні ймовірності
pi_0 = n0 / n_total
pi_1 = n1 / n_total
pi_2 = n2 / n_total

print("Апріорна ймовірність класу 0:", pi_0)
print("Апріорна ймовірність класу 1:", pi_1)
print("Апріорна ймовірність класу 2:", pi_2)


# 7. Реалізація функції для одного вектора

def qda_discriminant(x, mean_k, inv_cov_k, det_cov_k, prior_k):
    """
    Обчислює значення дискримінантної функції QDA для одного вектора x.
    
    x         — вектор ознак (1D)
    mean_k    — середній вектор класу
    inv_cov_k — обернена коваріаційна матриця класу
    det_cov_k — визначник коваріаційної матриці класу
    prior_k   — апріорна ймовірність класу
    """
    diff = x - mean_k
    quad = diff.T @ inv_cov_k @ diff
    return -0.5 * np.log(det_cov_k) - 0.5 * quad + np.log(prior_k)


# 8. Реалізація функції для всієї матриці тестових даних

import numpy as np

def qda_predict_all(X_test, means, inv_covs, det_covs, priors):
    """
    Обчислює дискримінантні значення та ймовірності для всієї матриці тестових даних.
    
    X_test  — матриця тестових даних (n_samples × n_features)
    means   — список середніх векторів класів
    inv_covs — список обернених коваріаційних матриць
    det_covs — список визначників коваріаційних матриць
    priors   — список апріорних ймовірностей класів
    """
    n_samples = X_test.shape[0]
    n_classes = len(means)

    # Матриця дискримінантних значень
    discriminants = np.zeros((n_samples, n_classes))

    for i in range(n_samples):
        x = X_test[i]
        for k in range(n_classes):
            diff = x - means[k]
            quad = diff.T @ inv_covs[k] @ diff
            discriminants[i, k] = -0.5 * np.log(det_covs[k]) - 0.5 * quad + np.log(priors[k])

    # Обчислення ймовірностей через softmax
    exp_scores = np.exp(discriminants - np.max(discriminants, axis=1, keepdims=True))
    probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # Прогноз класу
    predictions = np.argmax(discriminants, axis=1)

    return discriminants, probabilities, predictions


    # Середні вектори класів
mean_0 = X_train_0.mean(axis=0)
mean_1 = X_train_1.mean(axis=0)
mean_2 = X_train_2.mean(axis=0)

print("mean_0:", mean_0)
print("mean_1:", mean_1)
print("mean_2:", mean_2)


means = [mean_0, mean_1, mean_2]
inv_covs = [inv_cov_0, inv_cov_1, inv_cov_2]
det_covs = [np.linalg.det(cov_0), np.linalg.det(cov_1), np.linalg.det(cov_2)]
priors = [pi_0, pi_1, pi_2]

disc_vals, probs, preds = qda_predict_all(X_test, means, inv_covs, det_covs, priors)


# Формування списків параметрів для всіх класів
means = [mean_0, mean_1, mean_2]
inv_covs = [inv_cov_0, inv_cov_1, inv_cov_2]
det_covs = [np.linalg.det(cov_0), np.linalg.det(cov_1), np.linalg.det(cov_2)]
priors = [pi_0, pi_1, pi_2]

# Виклик функції для всієї тестової матриці
disc_vals, probs, preds = qda_predict_all(
    X_test,
    means,
    inv_covs,
    det_covs,
    priors
)

print("Дискримінантні значення:\n", disc_vals)
print("\nЙмовірності:\n", probs)
print("\nПередбачені класи:\n", preds)


# 9
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix

# Створення та навчання моделі sklearn QDA
qda_sklearn = QuadraticDiscriminantAnalysis()
qda_sklearn.fit(X_train, y_train)

# Прогнозування
y_pred_sklearn = qda_sklearn.predict(X_test)

# Оцінка точності
acc_sklearn = accuracy_score(y_test, y_pred_sklearn)
cm_sklearn = confusion_matrix(y_test, y_pred_sklearn)

print("Точність sklearn QDA:", acc_sklearn)
print("Матриця плутанини sklearn QDA:\n", cm_sklearn)



