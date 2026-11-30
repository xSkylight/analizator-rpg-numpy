"""Analiza statystyk postaci RPG. Wymaga Pandas: python -m pip install pandas."""

import pandas as pd


def main():
    dane = {
        "postac": [
            "Rycerz A", "Rycerz B", "Rycerz C",
            "Mag A", "Mag B", "Mag C",
            "Lucznik A", "Lucznik B", "Lucznik C",
        ],
        "klasa": [
            "Wojownik", "Wojownik", "Wojownik",
            "Mag", "Mag", "Mag",
            "Lucznik", "Lucznik", "Lucznik",
        ],
        "atak": [70, 75, 65, 95, 100, 90, 85, 82, 88],
        "obrona": [90, 85, 95, 35, 30, 40, 50, 55, 45],
        "wygrane": [6, 7, 5, 8, 7, 6, 7, 6, 8],
    }
    df = pd.DataFrame(dane)
    print("Dane początkowe")
    print(df.to_string(index=False))

    # Zadanie 1 — nazwy wszystkich postaci.
    print("\nZadanie 1 — Nazwy postaci")
    print(df["postac"].to_string(index=False))

    # Zadanie 2 — średni atak wszystkich postaci.
    print("\nZadanie 2 — Średni atak")
    print(f'{df["atak"].mean():.2f}')

    # Zadanie 3 — największa liczba wygranych walk.
    print("\nZadanie 3 — Największa liczba wygranych")
    print(df["wygrane"].max())

    # Zadanie 4 — zmiana w danych źródłowych, ponowne obliczenie i przywrócenie.
    print("\nZadanie 4 — Atak Rycerza A po zmianie z 70 na 100")
    indeks_rycerza = dane["postac"].index("Rycerz A")
    atak_poczatkowy = dane["atak"][indeks_rycerza]
    dane["atak"][indeks_rycerza] = 100
    df = pd.DataFrame(dane)
    print(f'Średni atak po zmianie: {df["atak"].mean():.2f}')
    dane["atak"][indeks_rycerza] = atak_poczatkowy
    df = pd.DataFrame(dane)
    print(f'Średni atak po przywróceniu danych: {df["atak"].mean():.2f}')

    # Zadanie 5 — postacie z co najmniej siedmioma wygranymi.
    print("\nZadanie 5 — Co najmniej 7 wygranych")
    print(df.loc[df["wygrane"] >= 7].to_string(index=False))

    # Zadanie 6 — sortowanie malejąco według ataku.
    print("\nZadanie 6 — Atak od największego do najmniejszego")
    print(df.sort_values("atak", ascending=False).to_string(index=False))

    # Zadanie 7 — średni atak w poszczególnych klasach.
    print("\nZadanie 7 — Średni atak według klasy")
    print(df.groupby("klasa", sort=False)["atak"].mean().to_string())

    # Dodatkowe wyniki do analizy AI, obliczone na danych początkowych.
    print("\nDane początkowe — Średnie statystyki według klasy")
    podsumowanie = df.groupby("klasa", sort=False)[["atak", "obrona", "wygrane"]].mean()
    print(podsumowanie.to_string(float_format=lambda wartosc: f"{wartosc:.2f}"))

    # Zadanie 8 — zmiana ataku Maga B przez loc i nowa średnia dla Magów.
    print("\nZadanie 8 — Średni atak Magów po zmianie ataku Maga B ze 100 na 90")
    df.loc[df["postac"] == "Mag B", "atak"] = 90
    print(f'{df.loc[df["klasa"] == "Mag", "atak"].mean():.2f}')


if __name__ == "__main__":
    main()
