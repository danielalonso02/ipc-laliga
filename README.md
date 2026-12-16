# Cómo usa cada equipo el balón · Posesión de valor

El % de posesión dice cuánto tiempo tienes el balón, no qué haces con él. Este proyecto reparte el tiempo con balón de LaLiga 2025/26 en **cinco tipos de posesión** (Defensiva, Gestión, Construcción, Territorial y Amenaza) y mide **cuánto vale cada tipo** con el xG neto que produce. El protagonista es ese reparto: el perfil de cada equipo y dónde está su valor. La **posesión de valor** (el % del valor de la posesión del partido que es tuyo; 50 = igualdad) es la cifra que lo resume.

Hallazgos principales: perder el balón en campo propio **resta** valor (peso −12,6), la Gestión ocupa el 14 % del tiempo y no vale casi nada (0,7), y el 34 % del valor sale del 7 % del tiempo que se juega en zona de Amenaza.

![Posesión de valor LaLiga 2025/26](outputs/posesion_valor_laliga_2025_26.png)

**Web interactiva:** https://danielalonso02.github.io/posesion-de-valor/ (en inglés: añade `?lang=en`) (reparto por tipos de los 20 equipos, perfil de equipo con mapa del campo, evolución por jornadas y explorador de partidos). Código en `web/` (`index.html` + `data.json`, solo datos agregados).

## Cómo se calcula

1. **Tiempo con balón.** El tiempo entre eventos se asigna al equipo con posesión, solo con balón en juego y huecos ≤ 10 s (unos 53 min por partido).
2. **Tipo de cada instante.** *Amenaza* = últimos 25 m y carril central; *Territorial* = resto del campo rival. En campo propio: *Defensiva* = pierde el balón en ≤ 10 s sin avanzar 10 m; *Construcción* = avanza ≥ 10 m en ≤ 10 s; *Gestión* = el resto.
3. **Peso de cada tipo.** Se calcula como el xG a favor menos el xG en contra (sin penaltis) en los 10 s siguientes, ponderado por tiempo y escalado con Amenaza = 100.
4. **Posesión de valor del equipo en un partido** = 100 · V_equipo / (V_equipo + V_rival), con V = Σ peso × segundos.

| Tipo | Peso original (intuición) | Peso aprendido con xG | IC 90 % | % del tiempo |
|---|---|---|---|---|
| Defensiva | 0 | **−12,6** | −14,0 a −11,5 | 8,7 |
| Gestión | 20 | **0,7** | 0,4 a 1,0 | 14,2 |
| Construcción | 40 | **11,5** | 10,5 a 12,3 | 30,4 |
| Territorial | 70 | **28,8** | 27,5 a 30,0 | 39,5 |
| Amenaza | 100 | **100** | – | 7,2 |

Los pesos de la 1.ª y la 2.ª vuelta casi no cambian (−13/1/12/28 frente a −12/0/11/30).

## Resultados (LaLiga 2025/26, 380 partidos, 20 equipos)

| Métrica | r con puntos | r con dif. de xG | Estabilidad pares/impares | 1.ª vuelta → puntos 2.ª | 1.ª vuelta → % xG 2.ª | r con field tilt |
|---|---|---|---|---|---|---|
| Posesión % | 0,64 | 0,62 | 0,89 | 0,62 | 0,50 | 0,84 |
| Field tilt | 0,64 | 0,67 | 0,82 | 0,65 | 0,54 | 1,00 |
| Posesión de valor con pesos fijos | 0,67 | 0,67 | 0,87 | 0,66 | 0,55 | 0,94 |
| **Posesión de valor (pesos con xG)** | **0,68** | **0,70** | **0,85** | **0,67** | **0,57** | **0,98** |
| Posesión de valor continua (modelo de xG) | 0,71 | 0,75 | 0,82 | 0,67 | 0,59 | 0,99 |
| % de xG | 0,85 | 0,98 | 0,49 | 0,61 | 0,63 | 0,64 |

Lo que aguanta y lo que no:

1. **Perder el balón atrás resta.** La posesión Defensiva tiene peso negativo: concede más xG del que genera. La Gestión vale casi cero y el valor se dispara cerca del área.
2. **La posesión de valor es estable y predice tan bien como el xG.** Repite el orden entre jornadas pares e impares (0,85) mucho mejor que el % de xG (0,49), y la 1.ª vuelta predice los puntos de la 2.ª igual o algo mejor (0,67 frente a 0,61 del xG y 0,62 de la posesión). Con 20 equipos, una correlación tiene un margen de unos ±0,3: no es una diferencia segura.
3. **A nivel de temporada es casi field tilt (r = 0,98).** Lo que aporta es el desglose por tipos, el peso negativo de la posesión Defensiva y la lectura partido a partido y por tramos.
4. **En formato de cuota, los pesos importan poco.** Con los pesos intuitivos el ranking casi no cambia (r = 0,67 frente a 0,68). Donde sí importan es en el mapa de valor y en la *calidad por segundo* (valor medio de cada segundo con balón, casi independiente de la posesión: r = 0,36).
5. **Mide dominio, no eficacia.** El Athletic tiene el 49,8 % de posesión y el 58,5 % del valor (3.º de la liga) y aun así acaba con 45 puntos. El Villarreal, con 72 puntos y el 56,6 % del xG, tiene una posesión de valor de 42,8: hace daño con transiciones cortas.
6. **El estado del rival no se puede medir con eventos.** Con tracking de Metrica, la posición del balón explica el 82 % de la altura del bloque rival, y estimarlo con las acciones defensivas del rival no añade nada. La presión sobre el poseedor casi no se puede predecir (R² ≈ 0,17). Por eso Defensiva se define por su consecuencia.
7. **La posesión de valor no gana partidos sueltos.** El equipo con más posesión de valor gana el 36 % de las veces, igual que el que tiene más posesión.

## Cómo reproducirlo

```bash
pip install -r requirements.txt
git clone https://github.com/metrica-sports/sample-data   # tracking abierto para la validación
python scripts/run_pipeline.py --eventos RUTA/eventos --xg RUTA/xg --metrica sample-data/data --out outputs
python scripts/build_web_data.py --eventos RUTA/eventos --xg RUTA/xg --out web/data.json
```

- `--eventos`: carpeta con los XML de eventos por partido. `--xg`: carpeta con los XML de xG por disparo.
- **Los datos de eventos no son abiertos y no se incluyen en el repositorio.** Solo se publican el código y los datos agregados de `outputs/` y `web/`.
- Cada script tarda alrededor de un minuto en un portátil.

## Estructura

```
src/posesion_valor/eventos.py     lectura de eventos y xG a pandas
src/posesion_valor/possession.py  segmentos con balón en juego, posesiones y ventana de 10 s (avance, pérdida, xG a favor y en contra)
src/posesion_valor/metric.py      5 tipos, pesos aprendidos con xG (con bootstrap), versión continua y posesión de valor por partido
src/posesion_valor/metrica.py     validación del "estado del rival" con tracking abierto de Metrica
src/posesion_valor/evaluate.py    comparación con posesión, field tilt, xG, puntos, estabilidad y predicción
src/posesion_valor/viz.py         figuras
scripts/run_pipeline.py, scripts/build_web_data.py
web/                   app interactiva (HTML + data.json agregado)
```

## Trabajos relacionados

La posesión de valor parte de una idea conocida en analítica de fútbol: dar valor a cada momento con balón según lo que suele producir después. Estos son los trabajos de referencia y en qué se diferencia este proyecto:

- **Expected Threat (xT).** Singh, K. (2018). *Introducing Expected Threat (xT)*. Da valor a cada zona del campo según la probabilidad de acabar en gol. Aquí se usan tipos de posesión en vez de una rejilla y mide tiempo en vez de acciones.
- **VAEP.** Decroos, T., Bransen, L., Van Haaren, J. y Davis, J. (2019). *Actions Speak Louder than Goals: Valuing Player Actions in Soccer*. KDD 2019. Valora cada acción por cómo cambia la probabilidad de marcar y de encajar. El peso neto de cada tipo (xG a favor menos en contra) sigue la misma lógica, aplicada a equipos y al tiempo.
- **Expected Possession Value (EPV).** Fernández, J., Bornn, L. y Cervone, D. (2019). *Decomposing the Immeasurable Sport: A deep learning expected possession value framework for soccer*. MIT Sloan Sports Analytics Conference. Es la versión con tracking completo de esta idea.
- **Pitch control.** Spearman, W. (2018). *Beyond Expected Goals*. MIT Sloan Sports Analytics Conference. Es la base para medir presión y espacio con tracking, que aquí queda como siguiente paso.
- **Field tilt.** Es el % del tiempo o de las acciones con balón en el último tercio. Es la métrica a la que más se parece la posesión de valor en la clasificación de temporada.

Datos: eventos y xG de LaLiga 2025/26 (con licencia, no incluidos) y [Metrica Sports sample-data](https://github.com/metrica-sports/sample-data) (tracking abierto).

### Sensibilidad a la ventana de tiempo

Pesos con los tipos fijos (definidos a 10 s) y el xG neto medido a 5, 10, 15 y 20 s:

| Ventana | Defensiva | Gestión | Construcción | Territorial | Amenaza | % del valor en Amenaza | r con el ranking a 10 s |
|---|---|---|---|---|---|---|---|
| 5 s | −4,1 | 0,1 | 1,3 | 14,8 | 100 | 55,0 | 0,99 |
| **10 s** | **−12,6** | **0,7** | **11,5** | **28,8** | **100** | **34,2** | **1** |
| 15 s | −18,6 | 2,1 | 20,6 | 36,3 | 100 | 27,2 | 1,00 |
| 20 s | −22,2 | 6,0 | 25,0 | 41,3 | 100 | 24,0 | 0,99 |

El orden de los tipos y la clasificación de equipos no cambian (r ≥ 0,99; el Athletic pasa de 60,6 a 56,8). Lo que sí cambia es el peso relativo: con ventanas más largas, los tipos alejados del área tienen tiempo de acabar en tiro y suben, así que la cuota de valor de Amenaza depende de la ventana elegida.

## Limitaciones

- Defensiva y Construcción se definen con lo que pasa en los 10 s siguientes: describen el uso de la posesión, no un estado previo. Su peso refleja en parte esa definición.
- La validación con tracking usa 2 partidos anónimos de Metrica. El siguiente paso es repetirla con SkillCorner Open Data.
- Una sola temporada y una sola liga. El xG es el de un modelo externo, no propio.

Autor: Daniel Alonso Curiel
