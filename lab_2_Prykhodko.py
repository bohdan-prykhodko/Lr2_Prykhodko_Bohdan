import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Вихідні дані ---
initial_population = np.array([100, 65, 78, 140])
fertility_rates = np.array([0.3, 2.5, 3.7, 0.3])
survival_rates = np.array([0.5, 0.9, 0.75])
years = 50
age_groups = ['0→1', '1→2', '2→3', '3→<4']

# --- Побудова матриці Леслі ---
def create_leslie_matrix(fertility, survival):
    n = len(fertility)
    L = np.zeros((n, n))
    L[0, :] = fertility
    for i in range(n - 1):
        L[i + 1, i] = survival[i]
    return L

L = create_leslie_matrix(fertility_rates, survival_rates)

# --- Симуляція ---
pop = np.zeros((years, len(initial_population)))
pop[0] = initial_population

for t in range(1, years):
    pop[t] = L @ pop[t - 1]

# --- Створення DataFrame ---
df = pd.DataFrame(pop, columns=age_groups)
df['Рік'] = np.arange(years)
df.set_index('Рік', inplace=True)
total_pop = df.sum(axis=1)

# --- ГРАФІК 1: Зміни чисельності за віковими групами ---
plt.figure(figsize=(10, 6))
for group in age_groups:
    plt.plot(df.index, df[group], label=f'Група {group}', linewidth=2)
plt.title("Динаміка чисельності за віковими групами")
plt.xlabel("Рік")
plt.ylabel("Кількість особин")
plt.legend()
plt.grid(True)
plt.show()

# --- ГРАФІК 2: Загальна чисельність ---
plt.figure(figsize=(8, 5))
plt.plot(df.index, total_pop, color='black', linewidth=2)
plt.title("Загальна чисельність популяції")
plt.xlabel("Рік")
plt.ylabel("Кількість особин")
plt.grid(True)
plt.show()

# --- ГРАФІК 3: Stacked area (вікова структура) ---
plt.figure(figsize=(10, 6))
plt.stackplot(df.index, [df[col] for col in age_groups], labels=age_groups)
plt.title("Вікова структура популяції (Stacked Area)")
plt.xlabel("Рік")
plt.ylabel("Кількість особин")
plt.legend(title="Вікові групи")
plt.show()

# --- ГРАФІК 4: Теплова карта ---
plt.figure(figsize=(8, 5))
plt.imshow(df[age_groups].T, aspect='auto', cmap='YlGnBu', origin='lower')
plt.colorbar(label='Кількість особин')
plt.xticks(ticks=np.arange(0, years, 5), labels=np.arange(0, years, 5))
plt.yticks(ticks=np.arange(len(age_groups)), labels=age_groups)
plt.title("Теплова карта: розподіл чисельності за віком і роками")
plt.xlabel("Рік")
plt.ylabel("Вікова група")
plt.show()

# --- ГРАФІК 5: Вікова піраміда для обраного року ---
selected_year = 10  # змінюй рік для перегляду
plt.figure(figsize=(6, 4))
plt.barh(age_groups, df.loc[selected_year, age_groups], color='teal')
plt.title(f"Вікова піраміда (рік {selected_year})")
plt.xlabel("Кількість особин")
plt.ylabel("Вікова група")
plt.grid(True, axis='x', linestyle='--', alpha=0.7)
plt.show()
