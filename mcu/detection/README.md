# MCU

## `infer.py`
- Roda o modelo de detecção pra todas as imagens em `val_imgs/images` (pegar a
  pasta do drive)
- Salva os resultados da detecção em `results/`
- Salva os tempos em `times.yaml`

## `val.py`
- Mostra as métricas (ap50, map50-95 etc.) para o modelo com base nos resultados
  em `results/` (rode `infer.py` antes)

## `perf.py`
- mostra mediana e p95 para os tempos coletados (rode `infer.py` antes)
