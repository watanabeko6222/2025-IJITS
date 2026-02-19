# 実行環境
ubuntu 22.04 LTS

## 環境の構築
uv のインストール:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

依存関係のセットアップ:
```bash
uv sync --frozen
```

## 最適化実行
```bash
uv run ga_exp_{50, 100, 150, kashiwa}
```
`results/ga_exp_50/{timestamp}` 以下にログと結果が保存される．
約2週間程度かかるので，Fig.12-17は既にresultsに格納されているものを使用する．

## 図の作成

Fig.6-7:
```bash
bash ./scripts/fig6-7.sh
```

Fig.8:
```bash
bash ./scripts/fig8.sh
```

Fig.10-11:
```bash
bash ./scripts/fig10-11.sh
```

Fig.12-16:
```bash
bash ./scripts/fig12-16.sh
```

Fig.17:
```bash
bash ./scripts/fig17.sh
```
