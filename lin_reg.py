import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t, f

a = 0.05
b = 1
c = 12

# а) линейно:Y = b0+b1*x+err;
# б) квадратично:Y = ax2+bx +c+err;

#Генерация массивов, пункт 1
def LineArray (b0=2, b1=3, sko=33, N=230):
    XLA = np.arange(1, N, 1)
    err = np.random.normal(0, sko, N-1)
    YLA = b0 + b1 * XLA + err
    return XLA, YLA

def SquareArea (a=0.05, b=1, c=12, sko=28, N=150):
    XSA = np.arange(1, N, 1)
    err = np.random.normal(0, sko, N-1)
    YSA = a * XSA**2 + b * XSA + c + err
    return XSA, YSA

#Функции рассчёта b0 и b1, пункт 2
def LeastSquaresMethod (X, Y):
    b1 = (np.mean(X*Y)-np.mean(X)*np.mean(Y)) / (np.mean(X**2)-np.mean(X)**2)
    b0 = np.mean(Y)- b1 * np.mean(X)
    return b0, b1

[XLA, YLA] = LineArray()
[XSA, YSA] = SquareArea()

# МНК для массивов
[b0, b1] = LeastSquaresMethod(XLA, YLA)
[b0S, b1S] = LeastSquaresMethod(XSA, YSA)  

eLA = YLA - (b0 + b1 * XLA)     
eSA = YSA - (b0S + b1S * XSA)    

#Тест ранговой корреляции Спирмена (линейная модель)
dLA = np.sort(XLA) - np.abs(np.sort(eLA))
rLA = 1 - 6 * np.sum(dLA**2) / (XLA.size * (XLA.size**2-1))
tLA = rLA*np.sqrt(XLA.size - 2) / np.sqrt(1-rLA**2)
ttableLA = t.ppf(1 - 0.05/2, XLA.size - 2)
print('Коэффициент Спирмена для линейной модели:', rLA)
print('Расчётная t-статистика для линейной модели:', tLA)
print('Табличный коэффициент Стьюдента для линейной модели:', ttableLA)
if abs(tLA) > ttableLA: print('Тест Спирмена для линейной модели: Гетероскедастичность')
else: print('Тест Спирмена для линейной модели: Гомоскедастичность')

#Тест Голдфелда-Квандта (линейная модель)
sortXLA = np.sort(XLA)
sortYLA = YLA[np.argsort(XLA)]
k = len(XLA) // 3
k = len(XLA) // 3
XLAk1 = sortXLA[:k]
YLAk1 = sortYLA[:k]
XLAk3 = sortXLA[2*k:]
YLAk3 = sortYLA[2*k:]
eLAk1 = YLAk1 - (b0 + b1 * XLAk1)
eLAk3 = YLAk3 - (b0 + b1 * XLAk3)
Sk1LA = np.sum(eLAk1**2)
Sk3LA = np.sum(eLAk3**2)
FLA = Sk3LA / Sk1LA
FLA = max(Sk1LA, Sk3LA) / min(Sk1LA, Sk3LA)
FtableLA = f.ppf(0.95, k-2, k-2)
print('F-статистика для линейной модели:', FLA, ' F табличное:', FtableLA)
if FLA > FtableLA: print ('Тест Голдфелда-Квандта для линейной модели: гипотеза об отсутствии гетероскедастичности отклоняется')
else: print('Тест Голдфелда-Квандта для линейной модели: гипотеза об отсутствии гетероскедастичности принимается')

#Тест ранговой корреляции Спирмена (квадратичная модель)
dSA = np.sort(XSA) - np.abs(np.sort(eSA))
rSA = 1 - 6 * np.sum(dSA**2) / (XSA.size * (XSA.size**2-1))
tSA = rSA*np.sqrt(XSA.size - 2) / np.sqrt(1-rSA**2)
ttableSA = t.ppf(1 - 0.05/2, XSA.size - 2)
print('Коэффициент Спирмена для квадратичной модели:', rSA)
print('Расчётная t-статистика для квадратичной модели:', tSA)
print('Табличный коэффициент Стьюдента для квадратичной модели:', ttableSA)
if abs(tSA) > ttableSA: print('Тест Спирмена для квадратичной модели: Гетероскедастичность')
else: print('Тест Спирмена для квадратичной модели: Гомоскедастичность')

#Тест Голдфелда-Квандта (квадратичная модель)
sortXSA = np.sort(XSA)
sortYSA = YSA[np.argsort(XSA)]
k = len(XSA) // 3
XSAk1 = sortXSA[:k]
YSAk1 = sortYSA[:k]
XSAk3 = sortXSA[2*k:]
YSAk3 = sortYSA[2*k:]
eSAk1 = YSAk1 - (a*XSAk1**2+b*XSAk1+c)
eSAk3 = YSAk3 - (a*XSAk3**2+b*XSAk3+c)
Sk1SA = np.sum(eSAk1**2)
Sk3SA = np.sum(eSAk3**2)
FSA = Sk3SA / Sk1SA
FtableSA = f.ppf(0.95, k-2, k-2)
print('F-статистика для квадратичной модели:', FSA, ' F табличное:', FtableSA)
if FSA > FtableSA: print ('Тест Голдфелда-Квандта для квадратичной модели: гипотеза об отсутствии гетероскедастичности отклоняется')
else: print('Тест Голдфелда-Квандта для квадратичной модели: гипотеза об отсутствии гетероскедастичности принимается')

#Построение графиков, пункт 3 (линейная модель)
SSE = np.sum(eLA**2)
SST = np.sum((YLA-YLA.mean())**2)
R2 = 1-SSE/SST
print("SSE линейной модели:", SSE, "R2 линейной модели", R2)

plt.subplot(2, 1, 1)
plt.scatter(XLA, YLA, color = 'pink')
plt.plot(XLA, b0 + b1 *XLA, color='red', label='прямая МНК')
plt.plot(XLA, 2 + 3 * XLA, color='green', label='исходная зависимость')
plt.title('График линейного распределения данных')
plt.xlabel('X')
plt.ylabel('Data')
plt.legend(loc='upper left')
plt.text(0.98, 0.05, f'SSE = {SSE:.4f}\nR² = {R2:.4f}', transform=plt.gca().transAxes, ha='right', bbox=dict(facecolor='white', alpha=0.8))
plt.subplot(2, 1, 2)
plt.scatter(XLA, eLA, color = 'pink')
plt.axhline(0, color = 'red')
plt.title('График распределения остатков')
plt.xlabel('X')
plt.ylabel('Величина остатков')
plt.tight_layout()
plt.show()
plt.hist(eLA, bins=20, color = 'pink', edgecolor='red')
plt.title('Гистограмма распределения остатков')
plt.xlabel('Остаток')
plt.ylabel('Частота')
plt.show()

#Построение графиков (квадратичная модель)
SSE = np.sum(eSA**2)
SST = np.sum((YSA-YSA.mean())**2)
R2 = 1-SSE/SST
print("SSE квадратичной модели:", SSE, "R2 квадратичной модели", R2)

plt.subplot(2, 1, 1)
plt.scatter(XSA, YSA, color = 'pink')
plt.plot(XSA, b0S + b1S * XSA, color='red', label='прямая МНК')
plt.plot(XSA, a*XSA**2 + b*XSA+c, color='green', label='исходная зависимость')
plt.title('График квадратичного распределения данных')
plt.xlabel('X')
plt.ylabel('Data')
plt.legend(loc='upper left')
plt.text(0.98, 0.05, f'SSE = {SSE:.4f}\nR² = {R2:.4f}', transform=plt.gca().transAxes, ha='right', bbox=dict(facecolor='white', alpha=0.8))
plt.subplot(2, 1, 2)
plt.scatter(XSA, eSA, color = 'pink')
plt.axhline(0, color = 'red')
plt.title('График распределения остатков')
plt.xlabel('X')
plt.ylabel('Величина остатков')
plt.tight_layout()
plt.show()
plt.hist(eSA, bins=20, color = 'pink', edgecolor='red')
plt.title('Гистограмма распределения остатков')
plt.xlabel('Остаток')
plt.ylabel('Частота')
plt.show()