import gc

import numpy as np
import torch

from lightx2v.models.networks.qwen_image.infer.offload.transformer_infer import QwenImageOffloadTransformerInfer
from lightx2v_platform.base.global_var import AI_DEVICE


class QwenImageTransformerInferCaching(QwenImageOffloadTransformerInfer):
    """Base class for feature caching implementations in QwenImage model."""

    def __init__(self, config):
        super().__init__(config)
        self.must_calc_steps = []
        if self.config.get("changing_resolution", False):
            self.must_calc_steps = self.config["changing_resolution_steps"]

    def set_scheduler(self, scheduler):
        """Set scheduler and store reference to self in scheduler for clear() support."""
        super().set_scheduler(scheduler)
        # Store reference so scheduler.clear() can call transformer_infer.clear()
        scheduler.transformer_infer = self

    def must_calc(self, step_index):
        """Check if this step must be calculated (no caching allowed)."""
        if step_index in self.must_calc_steps:
            return True
        return False


class QwenImageTransformerInferTeaCaching(QwenImageTransformerInferCaching):
    """
    TeaCache implementation for QwenImage model.
    
    TeaCache accelerates inference by reusing cached residuals when the 
    relative L1 distance between consecutive timestep embeddings is below
    a threshold, indicating similar noise patterns.
    """

    def __init__(self, config):
        super().__init__(config)
        self.teacache_thresh = config["teacache_thresh"]
        
        # Track accumulated L1 distances separately for conditional and unconditional
        self.accumulated_rel_l1_distance_even = 0
        self.previous_e0_even = None
        self.previous_residual_even = None
        
        self.accumulated_rel_l1_distance_odd = 0
        self.previous_e0_odd = None
        self.previous_residual_odd = None
        
        # Use ret_steps mode settings from config
        self.use_ret_steps = config.get("use_ret_steps", True)
        if self.use_ret_steps:
            self.coefficients = self.config.get("coefficients", [[1.0], [1.0]])[0]
            self.ret_steps = 5
            self.cutoff_steps = self.config["infer_steps"]
        else:
            self.coefficients = self.config.get("coefficients", [[1.0], [1.0]])[1]
            self.ret_steps = 1
            self.cutoff_steps = self.config["infer_steps"] - 1

    @torch.no_grad()
    def calculate_should_calc(self, temb_img_silu):
        """
        Determine if we should calculate this step or use cached residual.
        
        Uses relative L1 distance between current and previous timestep embeddings.
        If accumulated distance exceeds threshold, we must calculate.
        
        Args:
            temb_img_silu: Image timestep embedding after SiLU activation
            
        Returns:
            bool: True if calculation is needed, False if cache can be used
        """
        modulated_inp = temb_img_silu
        
        should_calc = False
        if self.scheduler.infer_condition:
            # Conditional path (prompt-guided)
            if self.scheduler.step_index < self.ret_steps or self.scheduler.step_index >= self.cutoff_steps:
                should_calc = True
                self.accumulated_rel_l1_distance_even = 0
            else:
                rescale_func = np.poly1d(self.coefficients)
                rel_l1 = ((modulated_inp - self.previous_e0_even.to(AI_DEVICE)).abs().mean() / 
                          self.previous_e0_even.to(AI_DEVICE).abs().mean()).cpu().item()
                self.accumulated_rel_l1_distance_even += rescale_func(rel_l1)
                
                if self.accumulated_rel_l1_distance_even < self.teacache_thresh:
                    should_calc = False
                else:
                    should_calc = True
                    self.accumulated_rel_l1_distance_even = 0
                    
            self.previous_e0_even = modulated_inp.clone()
            if self.config.get("cpu_offload", False):
                self.previous_e0_even = self.previous_e0_even.cpu()
        else:
            # Unconditional path (negative prompt)
            if self.scheduler.step_index < self.ret_steps or self.scheduler.step_index >= self.cutoff_steps:
                should_calc = True
                self.accumulated_rel_l1_distance_odd = 0
            else:
                rescale_func = np.poly1d(self.coefficients)
                rel_l1 = ((modulated_inp - self.previous_e0_odd.to(AI_DEVICE)).abs().mean() / 
                          self.previous_e0_odd.to(AI_DEVICE).abs().mean()).cpu().item()
                self.accumulated_rel_l1_distance_odd += rescale_func(rel_l1)
                
                if self.accumulated_rel_l1_distance_odd < self.teacache_thresh:
                    should_calc = False
                else:
                    should_calc = True
                    self.accumulated_rel_l1_distance_odd = 0
                    
            self.previous_e0_odd = modulated_inp.clone()
            if self.config.get("cpu_offload", False):
                self.previous_e0_odd = self.previous_e0_odd.cpu()

        if self.config.get("cpu_offload", False):
            modulated_inp = modulated_inp.cpu()
            del modulated_inp
            torch.cuda.empty_cache()
            gc.collect()

        return should_calc

    def infer(self, block_weights, pre_infer_out):
        """Main inference entry point with TeaCache logic."""
        hidden_states = pre_infer_out.hidden_states
        encoder_hidden_states = pre_infer_out.encoder_hidden_states
        temb_img_silu = pre_infer_out.temb_img_silu
        temb_txt_silu = pre_infer_out.temb_txt_silu
        image_rotary_emb = pre_infer_out.image_rotary_emb
        modulate_index = self.scheduler.modulate_index

        # Determine if we should calculate or use cache
        if self.scheduler.infer_condition:
            index = self.scheduler.step_index
            caching_records = self.scheduler.caching_records
            
            if index <= self.scheduler.infer_steps - 1:
                should_calc = self.calculate_should_calc(temb_img_silu)
                self.scheduler.caching_records[index] = should_calc
            
            if caching_records[index] or self.must_calc(index):
                hidden_states = self.infer_calculating(
                    block_weights.blocks,
                    hidden_states,
                    encoder_hidden_states,
                    temb_img_silu,
                    temb_txt_silu,
                    image_rotary_emb,
                    modulate_index,
                )
            else:
                hidden_states = self.infer_using_cache(hidden_states)
        else:
            # Unconditional path - use caching_records_2 if available
            index = self.scheduler.step_index
            if hasattr(self.scheduler, 'caching_records_2'):
                caching_records_2 = self.scheduler.caching_records_2
            else:
                # For schedulers without caching_records_2, use main records
                caching_records_2 = self.scheduler.caching_records
            
            if index <= self.scheduler.infer_steps - 1:
                should_calc = self.calculate_should_calc(temb_img_silu)
                if hasattr(self.scheduler, 'caching_records_2'):
                    self.scheduler.caching_records_2[index] = should_calc
            
            if caching_records_2[index] or self.must_calc(index):
                hidden_states = self.infer_calculating(
                    block_weights.blocks,
                    hidden_states,
                    encoder_hidden_states,
                    temb_img_silu,
                    temb_txt_silu,
                    image_rotary_emb,
                    modulate_index,
                )
            else:
                hidden_states = self.infer_using_cache(hidden_states)

        return hidden_states

    def infer_calculating(
        self,
        blocks,
        hidden_states,
        encoder_hidden_states,
        temb_img_silu,
        temb_txt_silu,
        image_rotary_emb,
        modulate_index,
    ):
        """Perform actual inference and cache the residual."""
        ori_hidden_states = hidden_states.clone()
        
        # We use QwenImageTransformerInfer.infer_calculating which iterates through blocks
        from lightx2v.models.networks.qwen_image.infer.transformer_infer import QwenImageTransformerInfer
        hidden_states = QwenImageTransformerInfer.infer_calculating(
            self,
            blocks,
            hidden_states,
            encoder_hidden_states,
            temb_img_silu,
            temb_txt_silu,
            image_rotary_emb,
            modulate_index,
        )
        
        # Store residual for caching
        if self.scheduler.infer_condition:
            self.previous_residual_even = hidden_states - ori_hidden_states
            if self.config.get("cpu_offload", False):
                self.previous_residual_even = self.previous_residual_even.cpu()
        else:
            self.previous_residual_odd = hidden_states - ori_hidden_states
            if self.config.get("cpu_offload", False):
                self.previous_residual_odd = self.previous_residual_odd.cpu()

        if self.config.get("cpu_offload", False):
            ori_hidden_states = ori_hidden_states.cpu()
            del ori_hidden_states
            torch.cuda.empty_cache()
            gc.collect()
            
        return hidden_states

    def infer_using_cache(self, hidden_states):
        """Reuse cached residual instead of full forward pass."""
        if self.scheduler.infer_condition:
            hidden_states = hidden_states + self.previous_residual_even.to(AI_DEVICE)
        else:
            hidden_states = hidden_states + self.previous_residual_odd.to(AI_DEVICE)
        return hidden_states

    def clear(self):
        """Clean up cached tensors to free memory."""
        if self.previous_residual_even is not None:
            self.previous_residual_even = self.previous_residual_even.cpu()
        if self.previous_residual_odd is not None:
            self.previous_residual_odd = self.previous_residual_odd.cpu()
        if self.previous_e0_even is not None:
            self.previous_e0_even = self.previous_e0_even.cpu()
        if self.previous_e0_odd is not None:
            self.previous_e0_odd = self.previous_e0_odd.cpu()

        self.previous_residual_even = None
        self.previous_residual_odd = None
        self.previous_e0_even = None
        self.previous_e0_odd = None

        self.accumulated_rel_l1_distance_even = 0
        self.accumulated_rel_l1_distance_odd = 0

        torch.cuda.empty_cache()
