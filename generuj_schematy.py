from __future__ import annotations

import matplotlib.patches as patches
import matplotlib.pyplot as plt

# Architektura sieci (zbiór digits: obrazy 8x8 = 64 cechy, 10 klas)
# Można podać dowolną liczbę warstw ukrytych, np. (16,), (32, 16), (64, 32, 16) lub ()
N_WE = 64
WARSTWY_UKRYTE: tuple[int, ...] = (32, 16)
N_WY = 10

KOLOR_N1 = "#1f77b4"
KOLOR_N2 = "#d65f00"
TLO_WE = "#e0e0e0"
TLO_UKR = "#aec7e8"
TLO_UKR_ALT = "#ffbb78"
TLO_WY = "#c7e9c0"
PALETA_WARSTW = ["#aec7e8", "#ffbb78", "#d6b8e8", "#f7b6d2", "#c5b0d5"]


def rysuj_wezel(ax, x, y, tekst, tlo, r=0.30, fs=7.5):
    ax.add_patch(patches.Circle((x, y), r, facecolor=tlo, edgecolor="black", lw=1.2, zorder=3))
    ax.text(x, y, tekst, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=4)


def rysuj_kropki(ax, x, y):
    ax.text(x, y, "⋮", ha="center", va="center", fontsize=16, fontweight="bold")


def polacz(ax, p1, p2, kolor, styl="-"):
    ax.annotate(
        "",
        xy=p2,
        xytext=p1,
        zorder=1,
        arrowprops=dict(
            arrowstyle="->",
            color=kolor,
            lw=1.2,
            ls=styl,
            shrinkA=12,
            shrinkB=12,
            alpha=0.8,
        ),
    )


def generuj_schemat_osobnika(
    n_we: int = N_WE,
    warstwy_ukryte: tuple[int, ...] = WARSTWY_UKRYTE,
    n_wy: int = N_WY,
    wyjscie: str = "schemat_osobnika.png",
):
    rozmiary = [n_we, *warstwy_ukryte, n_wy]
    liczba_warstw = len(rozmiary)
    geny_warstw = [curr * (prev + 1) for prev, curr in zip(rozmiary[:-1], rozmiary[1:])]
    genow_razem = sum(geny_warstw)
    arch_str = "→".join(str(s) for s in rozmiary)

    fig, ax = plt.subplots(figsize=(12.5, 7.8), dpi=150)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(
        f"Kodowanie wag sieci {arch_str} (zbiór digits) w chromosomie osobnika",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    # Pozycje X kolejnych warstw
    if liczba_warstw == 2:
        x_poz = [2.2, 10.3]
    else:
        krok = (11.1 - 1.4) / (liczba_warstw - 1)
        x_poz = [1.4 + i * krok for i in range(liczba_warstw)]

    y_wezly = [7.1, 6.3, 5.5, 4.0]
    wszystkie_wezly: list[list[tuple[float, float, str, str]]] = []

    for idx, (x, rozmiar) in enumerate(zip(x_poz, rozmiary)):
        if idx == 0:
            etykiety = ["x1", "x2", "x3", f"x{rozmiar}"]
            kolory = [TLO_WE] * 4
            naglowek = f"Wejście\n({rozmiar} pikseli)"
        elif idx == liczba_warstw - 1:
            etykiety = ["y0", "y1", "y2", f"y{rozmiar - 1}"]
            kolory = [TLO_WY] * 4
            naglowek = f"Wyjście\n({rozmiar} klas)"
        else:
            pref = f"H{idx}," if len(warstwy_ukryte) > 1 else "H"
            etykiety = [f"{pref}1", f"{pref}2", f"{pref}3", f"{pref}{rozmiar}"]
            tlo_warstwy = PALETA_WARSTW[(idx - 1) % len(PALETA_WARSTW)]
            kolory = [TLO_UKR, TLO_UKR_ALT, tlo_warstwy, tlo_warstwy]
            naglowek = f"Ukryta {idx}\n({rozmiar} neur.)"

        wezly = [(x, y, et, kol) for y, et, kol in zip(y_wezly, etykiety, kolory)]
        wszystkie_wezly.append(wezly)
        ax.text(x, 7.85, naglowek, ha="center", va="center", fontsize=9, fontweight="bold")

    # Połączenia wchodzące do 1. i 2. neuronu każdej warstwy trenowalnej
    for idx in range(1, liczba_warstw):
        poprzednia = wszystkie_wezly[idx - 1]
        biezaca = wszystkie_wezly[idx]
        for neur_idx, kolor, styl in [(0, KOLOR_N1, "-"), (1, KOLOR_N2, "--")]:
            cel = biezaca[neur_idx]
            for px, py, _, _ in poprzednia:
                polacz(ax, (px, py), (cel[0], cel[1]), kolor, styl)

    # Rysowanie węzłów i kropek
    for x, wezly in zip(x_poz, wszystkie_wezly):
        for wx, wy, tekst, tlo in wezly:
            rysuj_wezel(ax, wx, wy, tekst, tlo)
        rysuj_kropki(ax, x, 4.75)

    ax.text(
        6.25,
        3.25,
        "Każdy blok neuronu w warstwie l przechowuje wyłącznie swoje wagi wejściowe + bias "
        "(brak duplikacji wag między kolejnymi warstwami ukrytymi).",
        ha="center",
        va="center",
        fontsize=8.5,
        style="italic",
        color="#444444",
    )

    # --- Chromosom ---
    wzor = " + ".join(
        f"{curr}·({prev}+1)" for prev, curr in zip(rozmiary[:-1], rozmiary[1:])
    )
    ax.text(
        6.25,
        2.6,
        f"Reprezentacja osobnika (warstwy bloków [w_we | b]): {wzor} = {genow_razem} genów",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

    n_train = liczba_warstw - 1
    x_start, x_end = 0.5, 12.0
    odstep = 0.25
    szer_warstwy = (x_end - x_start - odstep * (n_train - 1)) / n_train
    y0, wys = 0.85, 1.15

    for idx in range(n_train):
        prev_size = rozmiary[idx]
        curr_size = rozmiary[idx + 1]
        bx = x_start + idx * (szer_warstwy + odstep)
        is_out = idx == n_train - 1
        tlo = TLO_WY if is_out else PALETA_WARSTW[idx % len(PALETA_WARSTW)]
        tytul = (
            f"Warstwa wyjściowa ({curr_size} bloków)"
            if is_out
            else f"Warstwa ukryta {idx + 1} ({curr_size} bloków)"
        )
        opis_bloku = f"Blok = {prev_size} w_we | 1 b  ({prev_size + 1} genów)"
        podpis_dol = f"{curr_size} · {prev_size + 1} = {geny_warstw[idx]} genów"

        ax.add_patch(
            patches.Rectangle(
                (bx, y0), szer_warstwy, wys, facecolor=tlo, edgecolor="black", lw=1.4
            )
        )
        ax.text(
            bx + szer_warstwy / 2,
            y0 + wys * 0.72,
            tytul,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            bx + szer_warstwy / 2,
            y0 + wys * 0.30,
            opis_bloku,
            ha="center",
            va="center",
            fontsize=8,
        )
        ax.text(
            bx + szer_warstwy / 2,
            y0 - 0.28,
            podpis_dol,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#333333",
        )

    plt.tight_layout()
    plt.savefig(wyjscie, dpi=150)
    plt.close()


if __name__ == "__main__":
    generuj_schemat_osobnika()
    print("Wygenerowano schemat osobnika.")
