import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

def generate_data(N=1000):
    mo = [3, 12, 8, 4]
    m1 = [6, 8, 11, 6]
    so = [1.5, 2, 1.5, 1]
    s1 = [1.5, 2, 1.5, 1]
    xo = np.random.normal(mo[0], so[0], (N, 1))
    x1 = np.random.normal(m1[0], s1[0], (N, 1))
    for i in range(1, 4):
        xo1 = np.random.normal(mo[i], so[i], (N, 1))
        xo = np.hstack((xo, xo1))
        x11 = np.random.normal(m1[i], s1[i], (N, 1))
        x1 = np.hstack((x1, x11))
    X = np.vstack((xo, x1))
    yo = np.zeros((N, 1))
    y1 = np.ones((N, 1))
    Y = np.vstack((yo, y1))
    return X, Y

def mix_data(X, Y):
    idx = np.random.permutation(len(X))
    return X[idx], Y[idx]

def plot_scatter(X, Y, title_prefix=''):
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    y = Y.ravel()
    plt.figure(figsize=(14, 8))
    for k, (i, j) in enumerate(pairs, 1):
        plt.subplot(2, 3, k)
        plt.scatter(X[y == 0, i], X[y == 0, j], s=8, label='y=0')
        plt.scatter(X[y == 1, i], X[y == 1, j], s=8, label='y=1')
        plt.title(f'{title_prefix}признаки {i} и {j}')
        plt.legend()
    plt.tight_layout()

def train_test_split(X, Y, train_frac=0.8):
    n_train = int(len(X) * train_frac)
    Xtr, Ytr = X[:n_train], Y[:n_train]
    Xte, Yte = X[n_train:], Y[n_train:]
    return Xtr, Ytr, Xte, Yte

def add_ones(X):
    return np.hstack((np.ones((X.shape[0], 1)), X))

def sigmoid(X1, w):
    z = X1 @ w
    return 1 / (1 + np.exp(-z))

def loss(y, p):
    eps = 1e-12                      # чтобы не получить log(0)
    p = np.clip(p, eps, 1 - eps)
    n = len(y)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) / n

def predict_class(y_pred, threshold=0.5):
    classes = np.zeros_like(y_pred)        
    for i in range(len(y_pred)):
        if y_pred[i] >= threshold:
            classes[i] = 1
        else:
            classes[i] = 0
    return classes

def accuracy(y, y_pred, threshold=0.5):
    classes = predict_class(y_pred, threshold)     
    correct = (classes == y)                       
    return np.sum(correct) / len(y) 

def gradient(X1, y, p):
    return X1.T @ (p - y) / len(y)

def logreg_train(Xtr, Ytr, Xte, Yte, alpha=0.1, epochs=50):
    mX = Xtr.mean(axis=0)
    stdX = Xtr.std(axis=0)
    Xtr1 = add_ones((Xtr - mX) / stdX)
    Xte1 = add_ones((Xte - mX) / stdX)

    w = np.ones((Xtr1.shape[1], 1))

    loss_tr = []    
    loss_te = []     
    acc_tr = []      
    acc_te = []      

    for epoch in range(epochs):
        p_tr = sigmoid(Xtr1, w)
        p_te = sigmoid(Xte1, w)

        loss_tr.append(loss(Ytr, p_tr))
        loss_te.append(loss(Yte, p_te))
        acc_tr.append(accuracy(Ytr, p_tr))
        acc_te.append(accuracy(Yte, p_te))

        n = len(Ytr)
        error = p_tr - Ytr
        for j in range(len(w)):
            w[j] = w[j] - alpha * np.sum(error * Xtr1[:, j:j+1]) / n

    return w, mX, stdX, loss_tr, loss_te, acc_tr, acc_te

def logreg_test(X, w, mX, stdX):
    X1 = add_ones((X - mX) / stdX)
    return sigmoid(X1, w)

def plot_history(loss_tr, loss_te, acc_tr, acc_te):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(loss_tr, label='train')
    plt.plot(loss_te, label='test')
    plt.xlabel('Эпоха')
    plt.ylabel('J(w)')
    plt.title('Функция потерь')
    plt.legend()
    plt.grid()
    plt.subplot(1, 2, 2)
    plt.plot(acc_tr, label='train')
    plt.plot(acc_te, label='test')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность')
    plt.title('Точность')
    plt.legend()
    plt.grid()
    plt.tight_layout()

def plot_one_hist(p, y, title):
    p = p.ravel()
    y = y.ravel()
    plt.hist(p[y == 0], bins=50, range=(0, 1), alpha=0.7, label='класс 0')
    plt.hist(p[y == 1], bins=50, range=(0, 1), alpha=0.7, label='класс 1')
    plt.title(title)
    plt.xlabel('Выход сигмоиды')
    plt.legend()

def plot_hist_sigmoid(p_tr, Ytr, p_te, Yte):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plot_one_hist(p_te, Yte, 'Test')
    plt.subplot(1, 2, 2)
    plot_one_hist(p_tr, Ytr, 'Train')
    plt.tight_layout()

def metrics(y, p, threshold=0.5):
    y = y.ravel()
    pred = predict_class(p.ravel(), threshold)
    TP = np.sum((pred == 1) & (y == 1))
    TN = np.sum((pred == 0) & (y == 0))
    FP = np.sum((pred == 1) & (y == 0))
    FN = np.sum((pred == 0) & (y == 1))
    acc = (TP + TN) / len(y)
    sens = TP / (TP + FN)   # чувствительность
    spec = TN / (TN + FP)   # специфичность
    return acc, sens, spec

def print_table(m_tr, m_te):
    print(f"{'':8}{'Точность':>12}{'Чувствит.':>12}{'Специфич.':>12}")
    print(f"{'Train':8}{m_tr[0]:12.4f}{m_tr[1]:12.4f}{m_tr[2]:12.4f}")
    print(f"{'Test':8}{m_te[0]:12.4f}{m_te[1]:12.4f}{m_te[2]:12.4f}")

def main():
    X, Y = generate_data()
    X, Y = mix_data(X, Y)
    plot_scatter(X, Y)

    Xtr, Ytr, Xte, Yte = train_test_split(X, Y)

    w, mX, stdX, loss_tr, loss_te, acc_tr, acc_te = logreg_train(Xtr, Ytr, Xte, Yte, alpha=0.1, epochs=50)
    plot_history(loss_tr, loss_te, acc_tr, acc_te)

    p_tr = logreg_test(Xtr, w, mX, stdX)
    p_te = logreg_test(Xte, w, mX, stdX)

    plot_hist_sigmoid(p_tr, Ytr, p_te, Yte)

    print_table(metrics(Ytr, p_tr), metrics(Yte, p_te))
    plt.show()

if __name__ == '__main__':
    main()