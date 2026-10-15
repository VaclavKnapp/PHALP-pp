import os
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from pycocotools import mask as mask_utils
from scenedetect import AdaptiveDetector, detect
from sklearn.linear_model import Ridge

from phalppp.phalp.configs.base import CACHE_DIR
from phalppp.phalp.external.deep_sort_ import nn_matching
from phalppp.phalp.external.deep_sort_.detection import Detection
from phalppp.phalp.external.deep_sort_.tracker import Tracker
from phalppp.phalp.models.hmar import HMAR
from phalppp.phalp.models.predictor import Pose_transformer_v2
from phalppp.phalp.utils import get_pylogger
from phalppp.phalp.utils.io import IO_Manager
from phalppp.phalp.utils.utils import (convert_pkl, get_prediction_interval,
                               progress_bar, smpl_to_pose_camera_vector)
from phalppp.phalp.utils.utils_dataset import process_image, process_mask
from phalppp.phalp.utils.utils_download import cache_url
from phalppp.phalp.utils.utils_tracks import backfill_track, relabel_track_id
# Lazy import of visualize/ modules: they pull in pyrender + pyopengl, which
# require EGL on Linux.  macOS has no EGL, so we defer these imports until
# setup_visualizer() is actually called (i.e. render.enable=True).
from phalppp.phalp.visualize.postprocessor import Postprocessor  # noqa: E402

log = get_pylogger(__name__)

class PHALP(nn.Module):

    def __init__(self, cfg):
        super(PHALP, self).__init__()

        self.cfg = cfg
        self.device = torch.device(self.cfg.device)
        self.io_manager = IO_Manager(self.cfg)

        # download wights and configs from Google Drive
        self.cached_download_from_drive()

        # setup HMR, and pose_predictor. Override this function to use your own model
        self.setup_hmr()

        # setup temporal pose predictor
        self.setup_predictor()

        # setup Detectron2, override this function to use your own model
        self.setup_detectron2()

        # create a visualizer
        self.setup_visualizer()

        # move to device
        self.to(self.device)

        # train or eval
        self.train() if(self.cfg.train) else self.eval()

        # create nessary directories
        self.default_setup()

    def setup_hmr(self):
        log.info("Loading HMAR model...")
        self.HMAR = HMAR(self.cfg)
        self.HMAR.load_weights(self.cfg.hmr.hmar_path)

    def setup_predictor(self):
        log.info("Loading Predictor model...")
        self.pose_predictor = Pose_transformer_v2(self.cfg, self)
        self.pose_predictor.load_weights(self.cfg.pose_predictor.weights_path)

    def setup_detectron2(self):
        log.info("Loading Detection model...")
        from detectron2 import model_zoo                      # detectron2 is optional: only PHALP's own detectors need it
        from phalppp.phalp.utils.utils_detectron2 import DefaultPredictor_Lazy
        if self.cfg.phalp.detector == 'maskrcnn':
            self.detectron2_cfg = model_zoo.get_config('new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py', trained=True)
            self.detectron2_cfg.model.roi_heads.box_predictor.test_score_thresh = 0.5
            self.detectron2_cfg.model.roi_heads.box_predictor.test_nms_thresh   = 0.4
            self.detector       = DefaultPredictor_Lazy(self.detectron2_cfg)
            self.class_names    = self.detector.metadata.get('thing_classes')
        elif self.cfg.phalp.detector == 'vitdet':
            from detectron2.config import LazyConfig
            import phalppp.phalp as phalp
            cfg_path = Path(phalp.__file__).parent/'configs'/'cascade_mask_rcnn_vitdet_h_75ep.py'
            self.detectron2_cfg = LazyConfig.load(str(cfg_path))
            self.detectron2_cfg.train.init_checkpoint = 'https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl'
            for i in range(3):
                self.detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.5
            self.detector = DefaultPredictor_Lazy(self.detectron2_cfg)
        else:
            raise ValueError(f"Detector {self.cfg.phalp.detector} not supported")

        # The second (proposal-driven) Mask R-CNN is only needed to turn
        # ground-truth boxes into masks.  It is loaded on first use instead
        # of eagerly, so plain video runs don't pay for a second detector.
        self.detector_x = None

    def setup_detectron2_with_RPN(self):
        log.info("Loading proposal-driven Mask R-CNN for ground-truth boxes...")
        from detectron2 import model_zoo
        from detectron2.config import get_cfg
        from phalppp.phalp.utils.utils_detectron2 import DefaultPredictor_with_RPN
        detectron2_cfg = get_cfg()
        detectron2_cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml"))
        detectron2_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        detectron2_cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST   = 0.4
        detectron2_cfg.MODEL.WEIGHTS   = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml")
        detectron2_cfg.MODEL.META_ARCHITECTURE =  "GeneralizedRCNN_with_proposals"
        # detectron2's CfgNode defaults MODEL.DEVICE to 'cuda'; override so it
        # matches the rest of the pipeline (cfg.device) -- e.g. 'mps' on Apple Silicon.
        detectron2_cfg.MODEL.DEVICE = str(self.cfg.device)
        self.detectron2_cfg_rpn = detectron2_cfg
        self.detector_x = DefaultPredictor_with_RPN(detectron2_cfg)

    def setup_deepsort(self):
        log.info("Setting up DeepSort...")
        metric  = nn_matching.NearestNeighborDistanceMetric(self.cfg, self.cfg.phalp.hungarian_th, self.cfg.phalp.past_lookback)
        self.tracker = Tracker(self.cfg, metric, max_age=self.cfg.phalp.max_age_track, n_init=self.cfg.phalp.n_init, phalp_tracker=self, dims=[4096, 4096, 99])

    def setup_visualizer(self):
        # Skip entirely when rendering is disabled -- this lets the tracker run
        # on platforms without an EGL-capable OpenGL stack (e.g. macOS).
        if not bool(getattr(self.cfg.render, "enable", False)):
            log.info("Skipping Visualizer setup (render.enable=False).")
            self.visualizer = None
            return
        log.info("Setting up Visualizer...")
        from phalppp.phalp.visualize.visualizer import Visualizer  # lazy: needs pyrender + EGL
        self.visualizer = Visualizer(self.cfg, self.HMAR)

    def setup_postprocessor(self):
        # by default this will not be initialized
        self.postprocessor = Postprocessor(self.cfg, self)

    def default_setup(self):
        # create subfolders for saving additional results
        try:
            os.makedirs(self.cfg.video.output_dir + '/results', exist_ok=True)
            os.makedirs(self.cfg.video.output_dir + '/results_tracks', exist_ok=True)
            os.makedirs(self.cfg.video.output_dir + '/_TMP', exist_ok=True)
            os.makedirs(self.cfg.video.output_dir + '/_DEMO', exist_ok=True)
        except:
            pass

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def track(self):

        eval_keys       = ['tracked_ids', 'tracked_bbox', 'tid', 'bbox', 'tracked_time']
        # PHALP++: save 'appe' (HMAR appearance embedding) so the output pkl
        # is sufficient to tune tau_appe / debug appearance fallback
        # decisions offline, even when render.enable=False.  It is 16 KB per
        # person per frame -- `phalp.save_appe=False` drops it for long
        # videos.  The heavy fields 'loca', 'pose', 'uv' remain gated on
        # render.enable since they're large and only needed for rendering.
        history_keys    = ['appe'] if bool(getattr(self.cfg.phalp, "save_appe", True)) else []
        if self.cfg.render.enable:
            history_keys += ['loca', 'pose', 'uv']
        prediction_keys = ['prediction_uv', 'prediction_pose', 'prediction_loca'] if self.cfg.render.enable else []
        extra_keys_1    = ['center', 'scale', 'size', 'img_path', 'img_name', 'class_name', 'conf', 'annotations']
        extra_keys_2    = ['smpl', 'camera', 'camera_bbox', '3d_joints', '2d_joints', 'mask', 'extra_data']
        history_keys    = history_keys + extra_keys_1 + extra_keys_2
        visual_store_   = eval_keys + history_keys + prediction_keys
        tmp_keys_       = ['uv', 'prediction_uv', 'prediction_pose', 'prediction_loca']

        # process the source video and return a list of frames
        # source can be a video file, a youtube link or a image folder
        io_data = self.io_manager.get_frames_from_source()
        list_of_frames, additional_data = io_data['list_of_frames'], io_data['additional_data']
        self.cfg.video_seq = io_data['video_name']
        pkl_path = self.cfg.video.output_dir + '/results/' + self.cfg.track_dataset + "_" + str(self.cfg.video_seq) + '.pkl'
        video_path = self.cfg.video.output_dir + '/' + self.cfg.base_tracker + '_' + str(self.cfg.video_seq) + '.mp4'

        # check if the video is already processed
        if(not(self.cfg.overwrite) and os.path.isfile(pkl_path)):
            return 0

        # eval mode
        self.eval()

        # setup rendering, deep sort and directory structure
        self.setup_deepsort()
        self.default_setup()

        log.info("Saving tracks at : " + self.cfg.video.output_dir + '/results/' + str(self.cfg.video_seq))

        # Optional frame window.  end_frame == -1 means "until the end"
        # (the old code sliced to a hard-coded 10 frames in that case).
        if self.cfg.phalp.start_frame != -1:
            end = None if int(self.cfg.phalp.end_frame) < 0 else int(self.cfg.phalp.end_frame)
            list_of_frames = list_of_frames[int(self.cfg.phalp.start_frame):end]
        list_of_frames = list(list_of_frames)
        list_of_shots  = set(int(s) for s in self.get_list_of_shots(list_of_frames))

        final_visuals_dic = {}
        n_init = int(self.cfg.phalp.n_init)

        try:
            for t_, frame_name in progress_bar(enumerate(list_of_frames), description="Tracking : " + self.cfg.video_seq, total=len(list_of_frames), disable=False):

                image_frame               = self.io_manager.read_frame(frame_name)
                img_height, img_width, _  = image_frame.shape
                new_image_size            = max(img_height, img_width)
                top, left                 = (new_image_size - img_height)//2, (new_image_size - img_width)//2,
                measurments               = [img_height, img_width, new_image_size, left, top]
                self.cfg.phalp.shot       = 1 if t_ in list_of_shots else 0

                if(self.cfg.render.enable):
                    # reset the renderer
                    # TODO: add a flag for full resolution rendering
                    self.cfg.render.up_scale = int(self.cfg.render.output_resolution / self.cfg.render.res)
                    self.visualizer.reset_render(self.cfg.render.res*self.cfg.render.up_scale)

                ############ detection ##############
                pred_bbox, pred_bbox_pad, pred_masks, pred_scores, pred_classes, gt_tids, gt_annots = self.get_detections(image_frame, frame_name, t_, additional_data, measurments)

                ############ Run EXTRA models to attach to the detections ##############
                extra_data = self.run_additional_models(image_frame, pred_bbox, pred_masks, pred_scores, pred_classes, frame_name, t_, measurments, gt_tids, gt_annots)

                ############ HMAR ##############
                detections = self.get_human_features(image_frame, pred_masks, pred_bbox, pred_bbox_pad, pred_scores, frame_name, pred_classes, t_, measurments, gt_tids, gt_annots, extra_data)

                ############ tracking ##############
                self.tracker.predict()
                self.tracker.update(detections, t_, frame_name, self.cfg.phalp.shot)

                ############ record the results ##############
                self._record_frame(final_visuals_dic, list_of_frames, t_, frame_name, image_frame,
                                   visual_store_, history_keys, prediction_keys)

                ############ save the video ##############
                if self.cfg.render.enable:
                    self._render_pending(final_visuals_dic, list_of_frames, t_, video_path, tmp_keys_)

            joblib.dump(final_visuals_dic, pkl_path, compress=3)
            self.io_manager.close_video()
            if(self.cfg.use_gt): joblib.dump(self.tracker.tracked_cost, self.cfg.video.output_dir + '/results/' + str(self.cfg.video_seq) + '_' + str(self.cfg.phalp.start_frame) + '_distance.pkl')

            return final_visuals_dic, pkl_path

        except Exception as e:
            # Never lose hours of tracking silently: write what we have to a
            # clearly-named partial file, then propagate the error (the old
            # code printed it and returned None, so callers saw "success").
            log.error("Tracking failed at frame %s: %s", locals().get("t_", "?"), e)
            log.error(traceback.format_exc())
            try:
                self.io_manager.close_video()
            except Exception:
                pass
            if final_visuals_dic:
                partial_path = pkl_path[:-4] + '_partial.pkl' if pkl_path.endswith('.pkl') else pkl_path + '_partial.pkl'
                for rec in final_visuals_dic.values():
                    rec.pop('frame', None)
                joblib.dump(final_visuals_dic, partial_path, compress=3)
                log.error("Partial results (%d frames) saved to %s", len(final_visuals_dic), partial_path)
            raise

    # ------------------------------------------------------------------
    # per-frame output bookkeeping
    # ------------------------------------------------------------------
    def _record_frame(self, final_visuals_dic, list_of_frames, t_, frame_name, image_frame,
                      visual_store_, history_keys, prediction_keys):
        """Write this frame's confirmed tracks into ``final_visuals_dic``,
        back-fill tracks that just got confirmed, and apply pending id merges."""
        n_init = int(self.cfg.phalp.n_init)
        rec = final_visuals_dic.setdefault(frame_name, {'time': t_, 'shot': self.cfg.phalp.shot, 'frame_path': frame_name})
        if self.cfg.render.enable:
            rec['frame'] = image_frame
        for key_ in visual_store_:
            rec[key_] = []

        # PHALP++: per-frame diagnostic (cfg.memory.save_diag), moved out of
        # the tracker so it is held once.
        mem_diag = self.tracker.tracked_memory_diag.pop(t_, None)
        if mem_diag is not None:
            rec['memory_diag'] = mem_diag

        for track in self.tracker.tracks:
            if not track.is_confirmed():
                continue
            hist = track.track_data['history'][-1]
            pred = track.track_data['prediction']

            rec['tid'].append(track.track_id)
            rec['bbox'].append(hist['bbox'])
            rec['tracked_time'].append(track.time_since_update)
            for hkey_ in history_keys:
                rec[hkey_].append(hist[hkey_])
            for pkey_ in prediction_keys:
                rec[pkey_].append(pred[pkey_.split('_')[1]][-1])

            if track.time_since_update != 0:
                continue
            rec['tracked_ids'].append(track.track_id)
            rec['tracked_bbox'].append(hist['bbox'])

            # A track that just got confirmed lived `n_init-1` frames as
            # tentative; write those frames out now.  A track promoted by a
            # merge carries the count in `pending_backfill`.
            if track.hits == n_init:
                n_back = n_init - 1
            else:
                n_back = int(getattr(track, "pending_backfill", 0))
            track.pending_backfill = 0
            if n_back > 0:
                backfill_track(final_visuals_dic, list_of_frames, t_, track, n_back,
                               history_keys, prediction_keys)

        # PHALP++: a young track was found to be an older identity --
        # relabel the frames it already emitted.
        for young_id, old_id, since_t in self.tracker.pop_id_merges():
            relabel_track_id(final_visuals_dic, list_of_frames, since_t, t_ - 1,
                             young_id, old_id, history_keys + prediction_keys)

    def _render_pending(self, final_visuals_dic, list_of_frames, t_, video_path, tmp_keys_):
        """Render frames whose tracks are final (``n_init`` frames behind) and
        drop the per-frame image / UV buffers afterwards."""
        n_init = int(self.cfg.phalp.n_init)
        if t_ < n_init:
            return
        d_ = n_init + 1 if (t_ + 1 == len(list_of_frames)) else 1
        for t__ in range(t_, t_ + d_):
            frame_key = list_of_frames[t__ - n_init]
            rendered_, f_size = self.visualizer.render_video(final_visuals_dic[frame_key])
            self.io_manager.save_video(video_path, rendered_, f_size, t=t__ - n_init)
            del final_visuals_dic[frame_key]['frame']
            for tkey_ in tmp_keys_:
                del final_visuals_dic[frame_key][tkey_]

    def get_detections(self, image, frame_name, t_, additional_data=None, measurments=None):

        if(frame_name in additional_data.keys()):
            from detectron2.structures import Boxes, Instances

            img_height, img_width, new_image_size, left, top = measurments

            gt_bbox = additional_data[frame_name]["gt_bbox"]
            if(len(additional_data[frame_name]["extra_data"]['gt_track_id']) > 0):
                ground_truth_track_id = additional_data[frame_name]["extra_data"]['gt_track_id']
            else:
                ground_truth_track_id = [-1 for i in range(len(gt_bbox))]

            if(len(additional_data[frame_name]["extra_data"]['gt_class']) > 0):
                ground_truth_annotations = additional_data[frame_name]["extra_data"]['gt_class']
            else:
                ground_truth_annotations = [[] for i in range(len(gt_bbox))]

            inst = Instances((img_height, img_width))
            bbox_array   = []
            class_array  = []
            scores_array = []

            # for ava bbox format
            # for bbox_ in gt_bbox:
            #     x1 = bbox_[0] * img_width
            #     y1 = bbox_[1] * img_height
            #     x2 = bbox_[2] * img_width
            #     y2 = bbox_[3] * img_height

            # for posetrack bbox format
            for bbox_ in gt_bbox:
                x1 = bbox_[0]
                y1 = bbox_[1]
                x2 = bbox_[2] + x1
                y2 = bbox_[3] + y1

                bbox_array.append([x1, y1, x2, y2])
                class_array.append(0)
                scores_array.append(1)

            bbox_array          = np.array(bbox_array)
            class_array         = np.array(class_array)
            box                 = Boxes(torch.as_tensor(bbox_array))
            inst.pred_boxes     = box
            inst.pred_classes   = torch.as_tensor(class_array)
            inst.scores         = torch.as_tensor(scores_array)

            if self.detector_x is None:
                self.setup_detectron2_with_RPN()
            outputs_x           = self.detector_x.predict_with_bbox(image, inst)
            instances_x         = outputs_x['instances']
            instances_people    = instances_x[instances_x.pred_classes==0]

            pred_bbox   = instances_people.pred_boxes.tensor.cpu().numpy()
            pred_masks  = instances_people.pred_masks.cpu().numpy()
            pred_scores = instances_people.scores.cpu().numpy()
            pred_classes= instances_people.pred_classes.cpu().numpy()

        else:
            outputs     = self.detector(image)
            instances   = outputs['instances']
            instances   = instances[instances.pred_classes==0]
            # ByteTrack-style low-confidence detections (cfg.phalp.byte_low_th
            # >= 0) are kept here and split by confidence inside the tracker.
            byte_low    = float(getattr(self.cfg.phalp, "byte_low_th", -1.0))
            score_th    = min(self.cfg.phalp.low_th_c, byte_low) if byte_low >= 0 else self.cfg.phalp.low_th_c
            instances   = instances[instances.scores>score_th]

            pred_bbox   = instances.pred_boxes.tensor.cpu().numpy()
            pred_masks  = instances.pred_masks.cpu().numpy()
            pred_scores = instances.scores.cpu().numpy()
            pred_classes= instances.pred_classes.cpu().numpy()

            ground_truth_track_id = [1 for i in list(range(len(pred_scores)))]
            ground_truth_annotations = [[] for i in list(range(len(pred_scores)))]

        return pred_bbox, pred_bbox, pred_masks, pred_scores, pred_classes, ground_truth_track_id, ground_truth_annotations

    def get_croped_image(self, image, bbox, bbox_pad, seg_mask):

        # Encode the mask for storing, borrowed from tao dataset
        # https://github.com/TAO-Dataset/tao/blob/master/scripts/detectors/detectron2_infer.py
        masks_decoded = np.array(np.expand_dims(seg_mask, 2), order='F', dtype=np.uint8)
        rles = mask_utils.encode(masks_decoded)
        for rle in rles:
            rle["counts"] = rle["counts"].decode("utf-8")

        seg_mask = seg_mask.astype(int)*255
        if(len(seg_mask.shape)==2):
            seg_mask = np.expand_dims(seg_mask, 2)
            seg_mask = np.repeat(seg_mask, 3, 2)

        center_      = np.array([(bbox[2] + bbox[0])/2, (bbox[3] + bbox[1])/2])
        scale_       = np.array([(bbox[2] - bbox[0]), (bbox[3] - bbox[1])])

        center_pad   = np.array([(bbox_pad[2] + bbox_pad[0])/2, (bbox_pad[3] + bbox_pad[1])/2])
        scale_pad    = np.array([(bbox_pad[2] - bbox_pad[0]), (bbox_pad[3] - bbox_pad[1])])
        mask_tmp     = process_mask(seg_mask.astype(np.uint8), center_pad, 1.0*np.max(scale_pad))
        image_tmp    = process_image(image, center_pad, 1.0*np.max(scale_pad))

        # bbox_        = expand_bbox_to_aspect_ratio(bbox, target_aspect_ratio=(192,256))
        # center_x     = np.array([(bbox_[2] + bbox_[0])/2, (bbox_[3] + bbox_[1])/2])
        # scale_x      = np.array([(bbox_[2] - bbox_[0]), (bbox_[3] - bbox_[1])])
        # mask_tmp     = process_mask(seg_mask.astype(np.uint8), center_x, 1.0*np.max(scale_x))
        # image_tmp    = process_image(image, center_x, 1.0*np.max(scale_x))

        masked_image = torch.cat((image_tmp, mask_tmp[:1, :, :]), 0)

        return masked_image, center_, scale_, rles, center_pad, scale_pad

    def run_additional_models(self, image_frame, pred_bbox, pred_masks, pred_scores, pred_classes, frame_name, t_, measurments, gt_tids, gt_annots):
        return list(range(len(pred_scores)))

    def get_human_features(self, image, seg_mask, bbox, bbox_pad, score, frame_name, cls_id, t_, measurments, gt=1, ann=None, extra_data=None):
        NPEOPLE = len(score)

        if(NPEOPLE==0): return []

        img_height, img_width, new_image_size, left, top = measurments
        ratio = 1.0/int(new_image_size)*self.cfg.render.res
        masked_image_list = []
        center_list = []
        scale_list = []
        rles_list = []
        selected_ids = []
        for p_ in range(NPEOPLE):
            if bbox[p_][2]-bbox[p_][0]<self.cfg.phalp.small_w or bbox[p_][3]-bbox[p_][1]<self.cfg.phalp.small_h:
                continue
            masked_image, center_, scale_, rles, center_pad, scale_pad = self.get_croped_image(image, bbox[p_], bbox_pad[p_], seg_mask[p_])
            masked_image_list.append(masked_image)
            center_list.append(center_pad)
            scale_list.append(scale_pad)
            rles_list.append(rles)
            selected_ids.append(p_)

        if(len(masked_image_list)==0): return []

        masked_image_list = torch.stack(masked_image_list, dim=0)
        BS = masked_image_list.size(0)

        with torch.no_grad():
            extra_args      = {}
            hmar_out        = self.HMAR(masked_image_list.to(self.device), **extra_args)
            uv_vector       = hmar_out['uv_vector']
            appe_embedding  = self.HMAR.autoencoder_hmar(uv_vector, en=True)
            appe_embedding  = appe_embedding.view(appe_embedding.shape[0], -1)
            pred_smpl_params, pred_joints_2d, pred_joints, pred_cam  = self.HMAR.get_3d_parameters(hmar_out['pose_smpl'], hmar_out['pred_cam'],
                                                                                               center=(np.array(center_list) + np.array([left, top]))*ratio,
                                                                                               img_size=self.cfg.render.res,
                                                                                               scale=np.max(np.array(scale_list), axis=1, keepdims=True)*ratio)
            pred_smpl_params = [{k:v[i].cpu().numpy() for k,v in pred_smpl_params.items()} for i in range(BS)]

            if(self.cfg.phalp.pose_distance=="joints"):
                pose_embedding  = pred_joints.cpu().view(BS, -1)
            elif(self.cfg.phalp.pose_distance=="smpl"):
                pose_embedding = []
                for i in range(BS):
                    pose_embedding_  = smpl_to_pose_camera_vector(pred_smpl_params[i], pred_cam[i])
                    pose_embedding.append(torch.from_numpy(pose_embedding_[0]))
                pose_embedding = torch.stack(pose_embedding, dim=0)
            else:
                raise ValueError("Unknown pose distance")
            pred_joints_2d_ = pred_joints_2d.reshape(BS,-1)/self.cfg.render.res
            pred_cam_ = pred_cam.view(BS, -1)
            pred_joints_2d_.contiguous()
            pred_cam_.contiguous()
            loca_embedding  = torch.cat((pred_joints_2d_, pred_cam_, pred_cam_, pred_cam_), 1)

        # keeping it here for legacy reasons (T3DP), but it is not used.
        # Stored as numpy: a torch view would make every per-track deepcopy of
        # the detection dict duplicate the whole batch's storage.
        full_embedding    = torch.cat((appe_embedding.cpu(), pose_embedding, loca_embedding.cpu()), 1).numpy()

        detection_data_list = []
        for i, p_ in enumerate(selected_ids):
            detection_data = {
                                "bbox"            : np.array([bbox[p_][0], bbox[p_][1], (bbox[p_][2] - bbox[p_][0]), (bbox[p_][3] - bbox[p_][1])]),
                                "mask"            : rles_list[i],
                                "conf"            : score[p_],

                                "appe"            : appe_embedding[i].cpu().numpy(),
                                "pose"            : pose_embedding[i].numpy(),
                                "loca"            : loca_embedding[i].cpu().numpy(),
                                "uv"              : uv_vector[i].cpu().numpy(),

                                "embedding"       : full_embedding[i],
                                "center"          : center_list[i],
                                "scale"           : scale_list[i],
                                "smpl"            : pred_smpl_params[i],
                                "camera"          : pred_cam_[i].cpu().numpy(),
                                "camera_bbox"     : hmar_out['pred_cam'][i].cpu().numpy(),
                                "3d_joints"       : pred_joints[i].cpu().numpy(),
                                "2d_joints"       : pred_joints_2d_[i].cpu().numpy(),
                                "size"            : [img_height, img_width],
                                "img_path"        : frame_name,
                                "img_name"        : frame_name.split('/')[-1] if isinstance(frame_name, str) else None,
                                "class_name"      : cls_id[p_],
                                "time"            : t_,

                                "ground_truth"    : gt[p_],
                                "annotations"     : ann[p_],
                                "extra_data"      : extra_data[p_] if extra_data is not None else None
                            }
            detection_data_list.append(Detection(detection_data))

        return detection_data_list

    def forward_for_tracking(self, vectors, attibute="A", time=1):

        if(attibute=="P"):

            vectors_pose         = vectors[0]
            vectors_data         = vectors[1]
            vectors_time         = vectors[2]

            en_pose              = torch.from_numpy(vectors_pose)
            en_data              = torch.from_numpy(vectors_data)
            en_time              = torch.from_numpy(vectors_time)

            if(len(en_pose.shape)!=3):
                en_pose          = en_pose.unsqueeze(0) # (BS, 7, pose_dim)
                en_time          = en_time.unsqueeze(0) # (BS, 7)
                en_data          = en_data.unsqueeze(0) # (BS, 7, 6)

            with torch.no_grad():
                pose_pred = self.pose_predictor.predict_next(en_pose, en_data, en_time, time)

            return pose_pred.cpu()


        if(attibute=="L"):
            vectors_loca         = vectors[0]
            vectors_time         = vectors[1]
            vectors_conf         = vectors[2]

            en_loca              = torch.from_numpy(vectors_loca)
            en_time              = torch.from_numpy(vectors_time)
            en_conf              = torch.from_numpy(vectors_conf)
            time                 = torch.from_numpy(time)

            if(len(en_loca.shape)!=3):
                en_loca          = en_loca.unsqueeze(0)
                en_time          = en_time.unsqueeze(0)
            else:
                en_loca          = en_loca.permute(0, 1, 2)

            BS = en_loca.size(0)
            t_ = en_loca.size(1)

            en_loca_xy           = en_loca[:, :, :90]
            en_loca_xy           = en_loca_xy.view(BS, t_, 45, 2)
            en_loca_n            = en_loca[:, :, 90:]
            en_loca_n            = en_loca_n.view(BS, t_, 3, 3)

            new_en_loca_n = []
            for bs in range(BS):
                x0_                  = np.array(en_loca_xy[bs, :, 44, 0])
                y0_                  = np.array(en_loca_xy[bs, :, 44, 1])
                # The depth term is log-linearly extrapolated; a non-positive
                # depth (garbage camera estimate from a bad crop) would turn
                # the whole prediction into NaN and poison the cost matrix.
                n_                   = np.log(np.clip(np.array(en_loca_n[bs, :, 0, 2]), 1e-6, None))
                t_                   = np.array(en_time[bs, :])

                loc_                 = torch.diff(en_time[bs, :], dim=0)!=0
                if(self.cfg.phalp.distance_type=="EQ_020" or self.cfg.phalp.distance_type=="EQ_021"):
                    loc_                 = 1
                else:
                    loc_                 = loc_.shape[0] - torch.sum(loc_)+1

                M = t_[:, np.newaxis]**[0, 1]
                time_ = 48 if time[bs]>48 else time[bs]

                clf = Ridge(alpha=5.0)
                clf.fit(M, n_)
                n_p = clf.predict(np.array([1, time_+1+t_[-1]]).reshape(1, -1))
                n_p = n_p[0]
                n_hat = clf.predict(np.hstack((np.ones((t_.size, 1)), t_.reshape((-1, 1)))))
                n_pi  = get_prediction_interval(n_, n_hat, t_, time_+1+t_[-1])

                clf  = Ridge(alpha=1.2)
                clf.fit(M, x0_)
                x_p  = clf.predict(np.array([1, time_+1+t_[-1]]).reshape(1, -1))
                x_p  = x_p[0]
                x_p_ = (x_p-0.5)*np.exp(n_p)/5000.0*256.0
                x_hat = clf.predict(np.hstack((np.ones((t_.size, 1)), t_.reshape((-1, 1)))))
                x_pi  = get_prediction_interval(x0_, x_hat, t_, time_+1+t_[-1])

                clf  = Ridge(alpha=2.0)
                clf.fit(M, y0_)
                y_p  = clf.predict(np.array([1, time_+1+t_[-1]]).reshape(1, -1))
                y_p  = y_p[0]
                y_p_ = (y_p-0.5)*np.exp(n_p)/5000.0*256.0
                y_hat = clf.predict(np.hstack((np.ones((t_.size, 1)), t_.reshape((-1, 1)))))
                y_pi  = get_prediction_interval(y0_, y_hat, t_, time_+1+t_[-1])

                new_en_loca_n.append([x_p_, y_p_, np.exp(n_p), x_pi/loc_, y_pi/loc_, np.exp(n_pi)/loc_, 1, 1, 0])
                en_loca_xy[bs, -1, 44, 0] = x_p
                en_loca_xy[bs, -1, 44, 1] = y_p

            new_en_loca_n        = torch.from_numpy(np.array(new_en_loca_n))
            xt                   = torch.cat((en_loca_xy[:, -1, :, :].view(BS, 90), (new_en_loca_n.float()).view(BS, 9)), 1)

        return xt

    def get_uv_distance(self, t_uv, d_uv):
        t_uv         = torch.from_numpy(t_uv).to(self.device).float()
        d_uv         = torch.from_numpy(d_uv).to(self.device).float()
        d_mask       = d_uv[3:, :, :]>0.5
        t_mask       = t_uv[3:, :, :]>0.5

        mask_dt      = torch.logical_and(d_mask, t_mask)
        mask_dt      = mask_dt.repeat(4, 1, 1)
        mask_        = torch.logical_not(mask_dt)

        t_uv[mask_]  = 0.0
        d_uv[mask_]  = 0.0

        with torch.no_grad():
            t_emb    = self.HMAR.autoencoder_hmar(t_uv.unsqueeze(0), en=True)
            d_emb    = self.HMAR.autoencoder_hmar(d_uv.unsqueeze(0), en=True)
        t_emb        = t_emb.view(-1)/10**3
        d_emb        = d_emb.view(-1)/10**3
        return t_emb.cpu().numpy(), d_emb.cpu().numpy(), torch.sum(mask_dt).cpu().numpy()/4/256/256/2

    def get_uv_distance_batch(self, t_uvs, d_uvs, pairs_i, pairs_j, chunk=64):
        """Batched version of :meth:`get_uv_distance`.

        ``t_uvs`` (n_s, 4, H, W) and ``d_uvs`` (n_d, 4, H, W) are the track
        samples' and the detections' UV maps; ``pairs_i`` / ``pairs_j`` index
        the (sample, detection) pairs to compare.  Every pair is masked to the
        texels visible on both sides -- exactly as the single-pair routine --
        and all pairs go through the autoencoder in a few large forward
        passes instead of two tiny ones per pair.  Inputs are never mutated.

        Returns ``(texture_distance (P,), overlap (P,))`` where
        ``texture_distance = 100 * ||e_t - e_d||^2`` with ``e = enc(.)/1e3``
        (same scale as ``_pdist``) and ``overlap`` matches the third return
        value of :meth:`get_uv_distance`.
        """
        pairs_i = np.asarray(pairs_i, dtype=np.int64)
        pairs_j = np.asarray(pairs_j, dtype=np.int64)
        P = int(pairs_i.size)
        dist = np.zeros(P, dtype=np.float64)
        cov  = np.zeros(P, dtype=np.float64)
        if P == 0:
            return dist, cov
        t_uvs = np.asarray(t_uvs)
        d_uvs = np.asarray(d_uvs)
        with torch.no_grad():
            for s in range(0, P, chunk):
                ii = pairs_i[s:s+chunk]
                jj = pairs_j[s:s+chunk]
                p  = int(ii.size)
                t  = torch.as_tensor(t_uvs[ii], dtype=torch.float32, device=self.device)
                d  = torch.as_tensor(d_uvs[jj], dtype=torch.float32, device=self.device)
                m  = torch.logical_and(d[:, 3:, :, :] > 0.5, t[:, 3:, :, :] > 0.5)   # (p, 1, H, W)
                mf = m.to(t.dtype)
                emb = self.HMAR.autoencoder_hmar(torch.cat((t * mf, d * mf), 0), en=True)
                emb = emb.reshape(2 * p, -1) / 10**3
                dist[s:s+p] = (torch.sum((emb[:p] - emb[p:]) ** 2, dim=1) * 100).cpu().numpy()
                cov[s:s+p]  = (m.sum(dim=(1, 2, 3)).to(torch.float64) / 256 / 256 / 2).cpu().numpy()
        return dist, cov

    def get_pose_distance(self, track_pose, detect_pose):
        """Compute pair-wise squared l2 distances between points in `track_pose` and `detect_pose`."""
        track_pose, detect_pose = np.asarray(track_pose), np.asarray(detect_pose)

        if(self.cfg.phalp.pose_distance=="smpl"):
            # remove additional dimension used for encoding location (last 3 elements)
            track_pose = track_pose[:, :-3]
            detect_pose = detect_pose[:, :-3]

        if len(track_pose) == 0 or len(detect_pose) == 0:
            return np.zeros((len(track_pose), len(detect_pose)))
        track_pose2, detect_pose2 = np.square(track_pose).sum(axis=1), np.square(detect_pose).sum(axis=1)
        r2 = -2. * np.dot(track_pose, detect_pose.T) + track_pose2[:, None] + detect_pose2[None, :]
        r2 = np.clip(r2, 0., float(np.inf))

        return r2

    def get_list_of_shots(self, list_of_frames):
        """Indices (into ``list_of_frames``) of the first frame of each new shot.

        PySceneDetect is run on a temporary video assembled from exactly the
        frames we are about to track, so the returned indices always line up
        with the tracking loop -- also when the frame list is a window of
        the source video or a list of (video, pts) tuples.
        """
        # https://github.com/Breakthrough/PySceneDetect
        list_of_shots = []
        if not self.cfg.detect_shots or len(list_of_frames) == 0:
            return list_of_shots

        video_tmp_name = self.cfg.video.output_dir + "/_TMP/" + str(self.cfg.video_seq) + "_shots.mp4"
        os.makedirs(os.path.dirname(video_tmp_name), exist_ok=True)
        video_file = None
        try:
            for ft_, fname_ in enumerate(list_of_frames):
                im_ = self.io_manager.read_frame(fname_)
                if im_ is None:
                    raise RuntimeError(f"Could not read frame {fname_!r} for shot detection")
                im_ = np.ascontiguousarray(im_)
                if ft_ == 0:
                    video_file = cv2.VideoWriter(video_tmp_name, cv2.VideoWriter_fourcc(*'mp4v'), 24,
                                                 frameSize=(im_.shape[1], im_.shape[0]))
                video_file.write(im_)
        finally:
            if video_file is not None:
                video_file.release()

        # Detect scenes in a video using PySceneDetect.
        try:
            scene_list = detect(video_tmp_name, AdaptiveDetector())
        finally:
            try:
                os.remove(video_tmp_name)
            except OSError:
                pass

        def _frame_num(tc):
            # PySceneDetect >= 0.6.4 exposes `frame_num`; older releases only `get_frames()`.
            return int(getattr(tc, "frame_num", None) if getattr(tc, "frame_num", None) is not None else tc.get_frames())

        for scene in scene_list:
            list_of_shots.append(_frame_num(scene[0]))
            list_of_shots.append(_frame_num(scene[1]))
        list_of_shots = np.unique(list_of_shots)
        list_of_shots = list_of_shots[1:-1]
        list_of_shots = [int(s) for s in list_of_shots if 0 < int(s) < len(list_of_frames)]
        log.info("Detected %d shot change%s%s", len(list_of_shots), "" if len(list_of_shots) == 1 else "s",
                 (" at frames: " + ", ".join(map(str, list_of_shots))) if list_of_shots else "")

        return list_of_shots

    def cached_download_from_drive(self, additional_urls=None):
        """Download a file from Google Drive if it doesn't exist yet.
        :param url: the URL of the file to download
        :param path: the path to save the file to
        """

        os.makedirs(os.path.join(CACHE_DIR, "phalp"), exist_ok=True)
        os.makedirs(os.path.join(CACHE_DIR, "phalp/3D"), exist_ok=True)
        os.makedirs(os.path.join(CACHE_DIR, "phalp/weights"), exist_ok=True)
        os.makedirs(os.path.join(CACHE_DIR, "phalp/ava"), exist_ok=True)

        smpl_path = os.path.join(CACHE_DIR, "phalp/3D/models/smpl/SMPL_NEUTRAL.pkl")

        if not os.path.exists(smpl_path):
            # The SMPL body model is licence-gated (https://smpl.is.tue.mpg.de); it is never downloaded silently.
            raise FileNotFoundError(
                f"SMPL model not found at {smpl_path}.  Register at https://smpl.is.tue.mpg.de, accept the licence and run "
                f"`python scripts/download_weights.py --smpl /path/to/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl` "
                f"(see README.md, 'Model weights').")

        additional_urls = additional_urls if additional_urls is not None else {}
        download_files = {
            "head_faces.npy"           : ["https://www.cs.utexas.edu/~pavlakos/phalp/3D/head_faces.npy", os.path.join(CACHE_DIR, "phalp/3D")],
            "mean_std.npy"             : ["https://www.cs.utexas.edu/~pavlakos/phalp/3D/mean_std.npy", os.path.join(CACHE_DIR, "phalp/3D")],
            "smpl_mean_params.npz"     : ["https://www.cs.utexas.edu/~pavlakos/phalp/3D/smpl_mean_params.npz", os.path.join(CACHE_DIR, "phalp/3D")],
            "SMPL_to_J19.pkl"          : ["https://www.cs.utexas.edu/~pavlakos/phalp/3D/SMPL_to_J19.pkl", os.path.join(CACHE_DIR, "phalp/3D")],
            "texture.npz"              : ["https://www.cs.utexas.edu/~pavlakos/phalp/3D/texture.npz", os.path.join(CACHE_DIR, "phalp/3D")],
            "bmap_256.npy"              : ["https://www.cs.utexas.edu/~pavlakos/phalp/bmap_256.npy", os.path.join(CACHE_DIR, "phalp/3D")],
            "fmap_256.npy"              : ["https://www.cs.utexas.edu/~pavlakos/phalp/fmap_256.npy", os.path.join(CACHE_DIR, "phalp/3D")],

            "hmar_v2_weights.pth"      : ["https://www.cs.utexas.edu/~pavlakos/phalp/weights/hmar_v2_weights.pth", os.path.join(CACHE_DIR, "phalp/weights")],
            "pose_predictor.pth"       : ["https://www.cs.utexas.edu/~pavlakos/phalp/weights/pose_predictor_40006.ckpt", os.path.join(CACHE_DIR, "phalp/weights")],
            "pose_predictor.yaml"      : ["https://www.cs.utexas.edu/~pavlakos/phalp/weights/config_40006.yaml", os.path.join(CACHE_DIR, "phalp/weights")],

            # data for ava dataset
            "ava_labels.pkl"           : ["https://www.cs.utexas.edu/~pavlakos/phalp/ava/ava_labels.pkl", os.path.join(CACHE_DIR, "phalp/ava")],
            "ava_class_mapping.pkl"   : ["https://www.cs.utexas.edu/~pavlakos/phalp/ava/ava_class_mappping.pkl", os.path.join(CACHE_DIR, "phalp/ava")],

        } | additional_urls # type: ignore

        for file_name, url in download_files.items():
            if not os.path.exists(os.path.join(url[1], file_name)):
                log.info("Downloading %s", file_name)
                # output = gdown.cached_download(url[0], os.path.join(url[1], file_name), fuzzy=True)
                output = cache_url(url[0], os.path.join(url[1], file_name))
                assert os.path.exists(os.path.join(url[1], file_name)), f"{output} does not exist"
