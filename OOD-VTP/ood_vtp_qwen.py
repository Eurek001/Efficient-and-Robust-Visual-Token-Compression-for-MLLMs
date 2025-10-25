import math
import random
from typing import Optional, Dict, List, Tuple, Union, Any
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLModel, 
    Qwen2_5_VLForConditionalGeneration,
    BaseModelOutputWithPast,
    Qwen2_5_VLCausalLMOutputWithPast,
    apply_multimodal_rotary_pos_emb,
    repeat_kv
)


class OODVTPMixin:
    
    def ood_vtp_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        ood_vtp_config: Optional[dict] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        
        OOD_VTP_k = ood_vtp_config.get('ood_vtp_k', 3) if ood_vtp_config else 3
        OOD_VTP_r = ood_vtp_config.get('ood_vtp_r', 0.5) if ood_vtp_config else 0.5
        method = ood_vtp_config.get('method', 'ood_vtp') if ood_vtp_config else 'ood_vtp'
        OOD_VTP_ks = ood_vtp_config.get('ood_vtp_ks', None) if ood_vtp_config else None
        image_token_positions = ood_vtp_config.get('image_token_positions', []) if ood_vtp_config else []
        video_token_positions = ood_vtp_config.get('video_token_positions', []) if ood_vtp_config else []
        percent = ood_vtp_config.get('percent', 0.5) if ood_vtp_config else 0.5

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                print("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
                use_cache = False

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            from transformers.cache_utils import DynamicCache
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        # OOD-VTP
        device = hidden_states.device
        batch_size, seq_length = hidden_states.shape[:2]
        vision_token_positions = image_token_positions + video_token_positions
        is_generation = seq_length == 1  
        pruned_mask = None
        
        if OOD_VTP_ks is not None and isinstance(OOD_VTP_ks, list):
            OOD_VTP_k = OOD_VTP_ks[0]  
            
        for layer_idx, decoder_layer in enumerate(self.layers):
            
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            current_attention_mask = causal_mask
            current_position_ids = position_ids
            current_position_embeddings = position_embeddings
            current_cache_position = cache_position

            if layer_idx == OOD_VTP_k and not is_generation:
                if OOD_VTP_ks is not None:
                    k = OOD_VTP_ks.index(OOD_VTP_k)
                    if k + 1 < len(OOD_VTP_ks):
                        OOD_VTP_k = OOD_VTP_ks[k + 1]

                all_vision_indices = []
                for start_idx, end_idx in vision_token_positions:
                    all_vision_indices.extend(range(start_idx, end_idx))
                    
                if all_vision_indices:
                    last_layer_attention = layer_outputs[1]  

                    attention_avg = torch.mean(last_layer_attention, dim=1)  

                    vision_attention_scores = self._calculate_vision_scores(
                        attention_avg, all_vision_indices, seq_length, method, percent
                    )

                    num_vision_tokens = len(all_vision_indices)
                    num_keep = max(1, round(num_vision_tokens * (1 - OOD_VTP_r)))
                    if OOD_VTP_r == 1:
                        num_keep = 0

                    if vision_token_positions:
                        vision_token_positions[0] = (15, 15 + num_keep)

                    keep_vision_indices = self._select_tokens(
                        vision_attention_scores, all_vision_indices, num_keep
                    )

                    (hidden_states, position_ids, position_embeddings, cache_position, 
                     causal_mask, pruned_mask) = self._prune_tokens(
                        hidden_states, position_ids, position_embeddings, cache_position,
                        attention_mask, past_key_values, output_attentions,
                        all_vision_indices, keep_vision_indices, seq_length, device
                    )
                    
                    seq_length = hidden_states.shape[1]
                    current_attention_mask = causal_mask
                    current_position_ids = position_ids
                    current_position_embeddings = position_embeddings
                    current_cache_position = cache_position

                    self.last_kept_indices = [idx - all_vision_indices[0] for idx in keep_vision_indices]

            current_output_attentions = False
            if layer_idx == OOD_VTP_k - 1:
                current_output_attentions = True  
            elif output_attentions:
                current_output_attentions = True

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    current_attention_mask,
                    current_position_ids,
                    past_key_values,
                    current_output_attentions,
                    use_cache,
                    current_cache_position,
                    current_position_embeddings,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=current_attention_mask,
                    position_ids=current_position_ids,
                    past_key_value=past_key_values,
                    output_attentions=current_output_attentions,
                    use_cache=use_cache,
                    cache_position=current_cache_position,
                    position_embeddings=current_position_embeddings,
                )

            hidden_states = layer_outputs[0]
            if use_cache:
                next_decoder_cache = layer_outputs[2 if current_output_attentions else 1]

            if current_output_attentions and all_self_attns is not None:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        
        result = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )
        
        if hasattr(result, '__dict__'):
            result.ood_vtp_pruned_mask = pruned_mask
        
        return result

    def _calculate_vision_scores(self, attention_avg, all_vision_indices, seq_length, method, percent):
        text_start_idx = max(all_vision_indices) + 1
        text_end_idx = seq_length
        all_text_len = text_end_idx - text_start_idx
        last_n = max(1, all_text_len //2)
        last_n_token_attention = attention_avg[0, -last_n:, :]
        vision_attention_scores = torch.max(last_n_token_attention[:, all_vision_indices], dim=0).values
            
        return vision_attention_scores

    def _select_tokens(self, vision_attention_scores, all_vision_indices, num_keep):
        _, top_indices = vision_attention_scores.topk(num_keep)
        return [all_vision_indices[i] for i in top_indices.cpu().tolist()]

    def _prune_tokens(self, hidden_states, position_ids, position_embeddings, cache_position,
                     attention_mask, past_key_values, output_attentions,
                     all_vision_indices, keep_vision_indices, seq_length, device):

        all_indices = list(range(seq_length))
        keep_indices = []
        
        for idx in all_indices:
            if idx not in all_vision_indices or idx in keep_vision_indices:
                keep_indices.append(idx)
        
        keep_indices = torch.tensor(keep_indices, device=device, dtype=torch.long)
        keep_indices = keep_indices.sort().values
        
        hidden_states = hidden_states[:, keep_indices, :]
        old_seq_length = seq_length
        seq_length = hidden_states.shape[1]
        
        position_ids = position_ids[:, :, keep_indices]
        
        if position_embeddings is not None:
            cos, sin = position_embeddings
            if keep_indices.max() < cos.shape[2]:
                cos = cos[:, :, keep_indices, :]
                sin = sin[:, :, keep_indices, :]
                position_embeddings = (cos, sin)
        
        if cache_position is not None:
            if len(cache_position) >= old_seq_length:
                new_cache_position = cache_position[keep_indices]
            else:
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                new_cache_position = torch.arange(
                    past_seen_tokens, past_seen_tokens + seq_length, 
                    device=hidden_states.device
                )
            cache_position = new_cache_position
        
        pruned_attention_mask = None
        if attention_mask is not None:
            pruned_attention_mask = attention_mask[:, keep_indices]
        
        causal_mask = self._update_causal_mask(
            pruned_attention_mask,
            hidden_states,
            cache_position,
            past_key_values, 
            output_attentions
        )
        
        return (hidden_states, position_ids, position_embeddings, cache_position, 
                causal_mask, keep_indices)


class OODVTPQwen2_5_VLModel(OODVTPMixin, Qwen2_5_VLModel):
    
    def __init__(self, config):
        super().__init__(config)
        self.last_kept_indices = None

    def get_vision_token_positions(self, input_ids, image_grid_thw, video_grid_thw):
        positions = []

        if image_grid_thw is not None:
            image_token_id = getattr(self.config, 'image_token_id', 151655)
            image_positions = (input_ids == image_token_id).nonzero(as_tuple=True)[1]
            if len(image_positions) > 0:
                start_pos = image_positions[0].item()
                end_pos = image_positions[-1].item() + 1
                positions.append((start_pos, end_pos))
        
        if video_grid_thw is not None:
            video_token_id = getattr(self.config, 'video_token_id', 151656)
            video_positions = (input_ids == video_token_id).nonzero(as_tuple=True)[1]
            if len(video_positions) > 0:
                start_pos = video_positions[0].item()
                end_pos = video_positions[-1].item() + 1
                positions.append((start_pos, end_pos))
        
        return positions


class OODVTPQwen2_5_VLForConditionalGeneration(OODVTPMixin, Qwen2_5_VLForConditionalGeneration):
    
    def __init__(self, config, ood_vtp_config=None):
        super().__init__(config)
        self.model = OODVTPQwen2_5_VLModel(config)
        self.ood_vtp_config = ood_vtp_config

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:

        # print('OOD-VTP forward called')
        
        return self.ood_vtp_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            rope_deltas=rope_deltas,
            cache_position=cache_position,
            ood_vtp_config=self.ood_vtp_config,
        )

    def ood_vtp_forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        ood_vtp_config: Optional[dict] = None,
    ) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:
        
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
            
            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.dtype)
                image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                n_image_features = image_embeds.shape[0]
                if n_image_tokens != n_image_features:
                    raise ValueError(
                        f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                    )

                mask = input_ids == self.config.image_token_id
                mask_unsqueezed = mask.unsqueeze(-1)
                mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                image_mask = mask_expanded.to(inputs_embeds.device)

                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                n_video_features = video_embeds.shape[0]
                if n_video_tokens != n_video_features:
                    raise ValueError(
                        f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                    )

                mask = input_ids == self.config.video_token_id
                mask_unsqueezed = mask.unsqueeze(-1)
                mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                video_mask = mask_expanded.to(inputs_embeds.device)

                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        if ood_vtp_config is None:
            ood_vtp_config = self.ood_vtp_config or {}
        else:
            merged_config = self.ood_vtp_config.copy() if self.ood_vtp_config else {}
            merged_config.update(ood_vtp_config)
            ood_vtp_config = merged_config

        if input_ids is not None:
            vision_positions = self.model.get_vision_token_positions(
                input_ids, image_grid_thw, video_grid_thw
            )
            ood_vtp_config['image_token_positions'] = []
            ood_vtp_config['video_token_positions'] = []
            
            for pos in vision_positions:
                ood_vtp_config['image_token_positions'].append(pos)

        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    second_per_grid_ts,
                    attention_mask,
                )
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.model.ood_vtp_forward(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            ood_vtp_config=ood_vtp_config,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            logits = logits.float()
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            from torch.nn import CrossEntropyLoss
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )