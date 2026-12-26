# Example brief

`l2f_maps.npz` holds 51 burned-ground maps of the RxCADRE 2012 burn L2F (6 m cells, about one map
per 4 min), reduced from `data/wasp/wasp_L2F.npz` (source and citation: `data/wasp/README.md`).
The assets in `assets.csv` are invented.

    argus-brief docs/examples/l2f_maps.npz --horizon 12 --map 20 \
        --assets docs/examples/assets.csv --out docs/examples/brief_de --lang de

What this forecast is worth, and where it is not worth anything: `docs/design/v2.6-arrival-value.md`.
