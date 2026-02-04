# =============================================================================
#  Imports
# =============================================================================

import numpy as np
import torch
from torchvision.ops import box_convert
import os
from tqdm import tqdm
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from sam2.sam2_video_predictor import SAM2VideoPredictor
from sam2.build_sam import build_sam2_video_predictor
import third_party.GroundingDINO.groundingdino.util.inference as GD

# =============================================================================
#  Helper functions
# =============================================================================

def create_temp_jpg_folder(renderer):
    dst_dir = os.path.join(renderer.output_dir_root, 'images_jpg')
    os.makedirs(dst_dir, exist_ok=True)
    print(f"[DEBUG] Creating JPG images in {dst_dir}...")
    for camera_number in tqdm(range(len(renderer))):
        new_filename = os.path.join(dst_dir, f"{camera_number:04}.jpg")
        if os.path.exists(new_filename):
            continue
        output_dir = os.path.join(renderer.render_folder_name(camera_number))
        image_path = os.path.join(output_dir, 'left.png')
        if not os.path.exists(image_path):
            print(f"[WARNING] Rendered image missing at {image_path}")
            continue
        image = Image.open(image_path)
        image.convert('RGB').save(new_filename)
    return dst_dir
        
def init_predictor(base_dir, renderer, args, device='cuda'):
    predictor = None
    if args.masker_SAM2_local:
        SAM2_dir = os.path.abspath(os.path.join(base_dir, 'third_party', 'segment-anything-2'))
        checkpoint = os.path.join(SAM2_dir, 'checkpoints', 'sam2_hiera_large.pt')
        model_cfg = 'sam2_hiera_l.yaml'
        cfg_path = os.path.join(SAM2_dir, 'sam2_configs')
        predictor = build_sam2_video_predictor(model_cfg, config_path=cfg_path, ckpt_path=checkpoint, device=device)
    else:
        predictor = SAM2VideoPredictor.from_pretrained("facebook/sam2-hiera-large", device=device)
    
    images_dir = create_temp_jpg_folder(renderer)
    inference_state = predictor.init_state(video_path=images_dir)

    GD_dir = os.path.join(base_dir, 'third_party', 'GroundingDINO')
    GD_model = GD.load_model(os.path.join(GD_dir, 'groundingdino', 'config', 'GroundingDINO_SwinT_OGC.py'), os.path.join(GD_dir, 'weights', 'groundingdino_swint_ogc.pth'))
    return GD_model, predictor, inference_state, images_dir

# =============================================================================
#  Class for SAM2 + Grounding_DINO
# =============================================================================

class Masker:
    def __init__(self, GD_model, predictor, inference_state, images_dir, renderer, stereo, args, image_number=0, visualize=False):
        self.GD_model = GD_model
        self.predictor = predictor
        self.inference_state = inference_state
        self.predictor.reset_state(self.inference_state)
        
        self.index = image_number
        self.renderer = renderer
        self.stereo = stereo

        image_filenames = [
            p for p in os.listdir(images_dir)
            if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
        ]
        image_filenames.sort(key=lambda p: int(os.path.splitext(p)[0]))
        
        # Ensure image_number is valid
        if self.index >= len(image_filenames):
            print(f"[WARNING] Image index {self.index} out of bounds. Using 0.")
            self.index = 0

        image_filename = os.path.join(self.renderer.output_dir_root, 'images_jpg', image_filenames[self.index])
        self.image = np.array(Image.open(image_filename))

        self.points = []
        
        if args.masker_automask:
            print(f"[DEBUG] Detecting object '{args.masker_prompt}' in frame {self.index}...")
            self.bboxes = self.get_GroundingDINO_bbox(image_filename, args.masker_prompt)
            print(f"[DEBUG] BBox result: {self.bboxes}")

            # Save debug image
            if self.bboxes is not None:
                debug_img = self.image.copy()
                box = self.bboxes
                x0, y0, x1, y1 = box.astype(int)
                cv2.rectangle(debug_img, (x0, y0), (x1, y1), (0, 255, 0), 10)
                Image.fromarray(debug_img).save("debug_detection.jpg")
        else:
            self.bboxes = None
        
        self.mask = None
        self.redraw(visualize=visualize)

    def get_GroundingDINO_bbox(self, image_path, prompt):
        IMAGE_PATH = image_path
        TEXT_PROMPT = prompt
        BOX_TRESHOLD = 0.15 # Lowered for better recall
        TEXT_TRESHOLD = 0.15
        
        image_source, image = GD.load_image(IMAGE_PATH)
        
        boxes, logits, phrases = GD.predict(
            model=self.GD_model,
            image=image,
            caption=TEXT_PROMPT,
            box_threshold=BOX_TRESHOLD,
            text_threshold=TEXT_TRESHOLD
        )
        
        h, w, _ = image_source.shape
        
        # === FALLBACK LOGIC ===
        if boxes.shape[0] == 0:
            print(f"[WARNING] No object found for '{prompt}'! Using CENTER fallback box.")
            # Center 50% box
            return np.array([w * 0.25, h * 0.25, w * 0.75, h * 0.75])
        # ======================

        boxes = boxes * torch.Tensor([w, h, w, h])
        return box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()[0]

    def redraw(self, visualize=True):
        if len(self.points) > 0 or self.bboxes is not None:
            self.predictor.reset_state(self.inference_state)
            points = np.array([point[0] for point in self.points]) if len(self.points) > 0 else None
            point_labels = np.array([point[1] for point in self.points]) if len(self.points) > 0 else None
            
            bbox = self.bboxes
            # === CRITICAL SHAPE FIX FOR SAM2 ===
            if bbox is not None:
                # Ensure box is 2D array (1, 4)
                if bbox.ndim == 1:
                    bbox = bbox[None, :]
            # ===================================

            print(f"[DEBUG] Adding to SAM2 - Points: {points}, Box: {bbox}")
            
            _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=self.index,
                obj_id=1,
                points=points,
                labels=point_labels,
                box=bbox
            )
            self.mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze(0)
            output_dir = self.renderer.render_folder_name(self.index)
            np.save(os.path.join(output_dir, 'left_mask.npy'), self.mask)
            plt.imsave(os.path.join(output_dir, 'left_mask.png'), self.mask)
        else:
            print("[DEBUG] No points or boxes to add. Mask is blank.")
            self.mask = np.zeros_like(self.image)[:, :, 0].astype(bool)

    # ... (Keep display_image, on_click, on_release, remove_bbox, remove_point, show_mask, show_points, show_box as originally provided) ...

    def segment(self):
        print("[DEBUG] Starting SAM2 Video Propagation...")
        for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(self.inference_state):
            mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze(0)
            output_dir = self.renderer.render_folder_name(out_frame_idx)
            np.save(os.path.join(output_dir, 'left_mask.npy'), mask)
            plt.imsave(os.path.join(output_dir, 'left_mask.png'), mask)
        plt.close('all')
        print("[DEBUG] Segmentation Complete.")