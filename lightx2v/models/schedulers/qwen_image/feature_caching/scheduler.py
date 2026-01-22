from lightx2v.models.schedulers.qwen_image.scheduler import QwenImageScheduler


class QwenImageSchedulerCaching(QwenImageScheduler):
    """
    Scheduler for TeaCache and other caching methods.
    
    Adds:
    - caching_records_2 for tracking unconditional path caching decisions
    - clear() method to cleanup transformer_infer cached tensors
    """

    def __init__(self, config):
        super().__init__(config)
        # Add second caching records for unconditional path (CFG)
        self.caching_records_2 = [True] * self.config["infer_steps"]

    def clear(self):
        """Clean up cached tensors in transformer_infer."""
        if hasattr(self, 'transformer_infer') and self.transformer_infer is not None:
            self.transformer_infer.clear()
