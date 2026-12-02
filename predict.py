"""Gyakorlati parancssori (CLI) predikciós eszköz műszerfal-jelzések felismeréséhez.

Valós fotókhoz optimalizálva:
- EXIF tájolás + átlátszó PNG (RGBA) intelligens kezelés
- Képarány-megtartó négyzetesítés + automatikus ikon-kivágás (Auto-ROI)
- 6-nézetes Test-Time Augmentation (TTA)

Használat:
    python predict.py --image sajat_foto.jpg --gradcam out_cam.png
    python predict.py --image sajat_foto.jpg --zoom 0.65 --model resnet18_finetuned
"""

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from PIL import Image

from src.config import CLASS_NAMES, DASHBOARD_CLASSES, IMG_SIZE, METRICS_DIR, MODELS_DIR
from src.dataset_torch import get_transforms
from src.inference_utils import load_image_smart_rgb, predict_with_tta
from src.interpretability import GradCAM, overlay_gradcam
from src.models import build_model, get_target_gradcam_layer
from src.utils import get_device, load_json


def predict_image(
    image_path: Path,
    model_run_name: str | None = None,
    gradcam_out: Path | None = None,
    top_k: int = 3,
    use_auto_roi: bool = True,
    use_tta: bool = True,
    zoom_fraction: float = 1.0,
) -> dict:
    device = get_device()

    if model_run_name is None:
        eval_path = METRICS_DIR / "test_evaluation_report.json"
        if eval_path.exists():
            model_run_name = str(load_json(eval_path)["selected_best_model_by_validation"])
        else:
            model_run_name = "resnet18_finetuned"

    ckpt_path = MODELS_DIR / f"{model_run_name}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Nem található a betanított modell: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_key = ckpt["model_key"]
    dropout_p = ckpt["config"].get("dropout_p", 0.3)

    model = build_model(model_key, dropout_p=dropout_p)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    _, eval_tf = get_transforms(img_size=IMG_SIZE, augment=False)
    rgb_pil = load_image_smart_rgb(image_path)

    probs, processed_pil, roi_applied = predict_with_tta(
        model=model,
        pil_rgb=rgb_pil,
        eval_tf=eval_tf,
        device=device,
        img_size=IMG_SIZE,
        use_auto_roi=use_auto_roi,
        use_tta=use_tta,
        zoom_fraction=zoom_fraction,
    )

    top_indices = np.argsort(probs)[::-1][:top_k]
    top_preds = []
    for idx in top_indices:
        cls_name = CLASS_NAMES[int(idx)]
        info = DASHBOARD_CLASSES[cls_name]
        top_preds.append(
            {
                "class": cls_name,
                "hu_name": info["hu_name"],
                "severity": info["severity"],
                "probability": round(float(probs[idx]), 4),
                "advice": info["advice"],
            }
        )

    if gradcam_out is not None:
        target_layer = get_target_gradcam_layer(model, model_key)
        gcam = GradCAM(model, target_layer)
        try:
            inp = eval_tf(processed_pil).unsqueeze(0).to(device)
            cam, _, _ = gcam.generate(inp, class_idx=int(top_indices[0]))
            blended = overlay_gradcam(np.asarray(processed_pil, dtype=np.uint8), cam, alpha=0.45)
            gradcam_out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(blended).save(gradcam_out)
        finally:
            gcam.close()

    return {
        "image": str(image_path),
        "model": model_run_name,
        "roi_applied": roi_applied,
        "tta_used": use_tta,
        "best_prediction": top_preds[0],
        "top_k": top_preds,
        "low_confidence_warning": top_preds[0]["probability"] < 0.70,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Műszerfalon felvillanó jelzés azonosítása képről.")
    parser.add_argument("--image", type=Path, required=True, help="Bemeneti kép elérési útja")
    parser.add_argument("--model", type=str, default=None, help="Modell neve (pl. resnet18_finetuned, mobilenet_v3_small, custom_cnn)")
    parser.add_argument("--gradcam", type=Path, default=None, help="Opcionális Grad-CAM kimeneti PNG útvonal")
    parser.add_argument("--topk", type=int, default=3, help="Hány legvalószínűbb osztályt írjon ki")
    parser.add_argument("--zoom", type=float, default=1.0, help="Középre vágási arány (0.35..1.0)")
    parser.add_argument("--no-roi", action="store_true", help="Automatikus ikon-kivágás kikapcsolása")
    parser.add_argument("--no-tta", action="store_true", help="Test-Time Augmentation kikapcsolása")
    args = parser.parse_args()

    res = predict_image(
        args.image,
        model_run_name=args.model,
        gradcam_out=args.gradcam,
        top_k=args.topk,
        use_auto_roi=not args.no_roi,
        use_tta=not args.no_tta,
        zoom_fraction=args.zoom,
    )
    best = res["best_prediction"]

    print("\n" + "=" * 68)
    print(f"Modell:         {res['model']} (Auto-ROI={res['roi_applied']}, TTA={res['tta_used']})")
    print(f"Kép:            {res['image']}")
    print(f"Azonosított:    {best['hu_name']} ({best['class']})")
    print(f"Súlyosság:      {best['severity']}")
    print(f"Bizonyosság:    {best['probability'] * 100:.1f}%")
    if res["low_confidence_warning"]:
        print("FIGYELEM:       Alacsony konfidencia (<70%)! Próbáld közelebbről kivágni (--zoom 0.6) vagy élesebb fotóval.")
    print(f"Teendő:         {best['advice']}")
    print("-" * 68)
    print("Top-K valószínűségek:")
    for rank, item in enumerate(res["top_k"], start=1):
        print(f"  {rank}. {item['hu_name']:38s} ({item['class']:15s}) -> {item['probability']*100:5.1f}%")
    if args.gradcam:
        print(f"\nGrad-CAM hőtérkép elmentve: {args.gradcam}")
    print("=" * 68)


if __name__ == "__main__":
    main()
