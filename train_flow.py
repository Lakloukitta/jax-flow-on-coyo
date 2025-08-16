import utils.net_patch 

try:
    from localutils.debugger import enable_debug
    enable_debug()
except Exception:
    pass

from typing import Any
import numpy as np
import tqdm

import jax
import jax.numpy as jnp
import flax
import optax
import wandb

from absl import app, flags
from functools import partial
from ml_collections import config_flags
import ml_collections

try:
    import tensorflow as tf
    import tensorflow_datasets as tfds
    try:
        tf.config.set_visible_devices([], "GPU")
        tf.config.set_visible_devices([], "TPU")
    except Exception:
        pass
except Exception:
    tf = None
    tfds = None

import matplotlib.pyplot as plt

from utils.wandb import setup_wandb, default_wandb_config
from utils.train_state import TrainState, target_update
from utils.checkpoint import Checkpoint
from utils.stable_vae import StableVAE
from diffusion_transformer import DiT

FLAGS = flags.FLAGS
flags.DEFINE_string('dataset_name', 'imagenet256', 'Environment name.')
flags.DEFINE_string('load_dir', None, 'Logging dir (if not None, save params).')
flags.DEFINE_string('save_dir', None, 'Logging dir (if not None, save params).')
flags.DEFINE_string('fid_stats', None, 'FID stats file.')
flags.DEFINE_integer('seed', np.random.choice(1000000), 'Random seed.')
flags.DEFINE_integer('log_interval', 1000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 50000, 'Eval interval.')
flags.DEFINE_integer('save_interval', 200000, 'Save interval.')
flags.DEFINE_integer('batch_size', 256, 'Global mini-batch size.')
flags.DEFINE_integer('max_steps', int(1_000_000), 'Number of training steps.')
flags.DEFINE_integer('debug_overfit', 0, 'Debug overfitting.')

flags.DEFINE_boolean('coyo_stream_np', False,
                     'Use COYO-700M via HF streaming (pure NumPy, no TensorFlow).')
flags.DEFINE_integer('image_size', 256,
                     'Target resolution for streamed images (used by COYO streaming).')

model_config = ml_collections.ConfigDict({
    'lr': 0.0001,
    'beta1': 0.9,
    'beta2': 0.99,
    'hidden_size': 64,  
    'patch_size': 8,    
    'depth': 2,         
    'num_heads': 2,     
    'mlp_ratio': 1,     
    'class_dropout_prob': 0.1,
    'num_classes': 1000,
    'denoise_timesteps': 32,
    'cfg_scale': 4.0,
    'target_update_rate': 0.9999,
    't_sampler': 'log-normal',
    't_conditioning': 1,
    'preset': 'debug',
    'use_stable_vae': 1,
})

preset_configs = {
    'debug':     {'hidden_size': 64,   'patch_size': 8, 'depth': 2,  'num_heads': 2,  'mlp_ratio': 1},
    'big':       {'hidden_size': 768,  'patch_size': 2, 'depth': 12, 'num_heads': 12, 'mlp_ratio': 4},
    'semilarge': {'hidden_size': 1024, 'patch_size': 2, 'depth': 22, 'num_heads': 16, 'mlp_ratio': 4},
    'large':     {'hidden_size': 1024, 'patch_size': 2, 'depth': 24, 'num_heads': 16, 'mlp_ratio': 4},
    'xlarge':    {'hidden_size': 1152, 'patch_size': 2, 'depth': 28, 'num_heads': 16, 'mlp_ratio': 4},
}

wandb_config = default_wandb_config()
wandb_config.update({'project': 'flow', 'name': 'flow_{dataset_name}'})
config_flags.DEFINE_config_dict('wandb', wandb_config, lock_config=False)
config_flags.DEFINE_config_dict('model', model_config, lock_config=False)

def get_x_t(images, eps, t):
    t = jnp.clip(t, 0, 1 - 0.01)
    return (1 - t) * eps + t * images

def get_v(images, eps):
    return images - eps

class FlowTrainer(flax.struct.PyTreeNode):
    rng: Any
    model: TrainState
    model_eps: TrainState
    config: dict = flax.struct.field(pytree_node=False)

    @partial(jax.pmap, axis_name='data')
    def update(self, images, labels, pmap_axis='data'):
        new_rng, label_key, time_key, noise_key = jax.random.split(self.rng, 4)

        def loss_fn(params):
            if self.config['t_sampler'] == 'log-normal':
                t = jax.random.normal(time_key, (images.shape[0],))
                t = 1 / (1 + jnp.exp(-t))
            else:
                t = jax.random.uniform(time_key, (images.shape[0],), minval=0, maxval=1)

            t_full = t[:, None, None, None]
            eps = jax.random.normal(noise_key, images.shape)
            x_t = get_x_t(images, eps, t_full)
            v_t = get_v(images, eps)

            if self.config['t_conditioning'] == 0:
                t = jnp.zeros_like(t)

            v_prime = self.model(x_t, t, labels, train=True, rngs={'label_dropout': label_key}, params=params)
            loss = jnp.mean((v_prime - v_t) ** 2)

            return loss, {
                'l2_loss': loss,
                'v_abs_mean': jnp.abs(v_t).mean(),
                'v_pred_abs_mean': jnp.abs(v_prime).mean(),
            }

        grads, info = jax.grad(loss_fn, has_aux=True)(self.model.params)
        grads = jax.lax.pmean(grads, axis_name=pmap_axis)
        info = jax.lax.pmean(info, axis_name=pmap_axis)

        updates, new_opt_state = self.model.tx.update(grads, self.model.opt_state, self.model.params)
        new_params = optax.apply_updates(self.model.params, updates)
        new_model = self.model.replace(step=self.model.step + 1, params=new_params, opt_state=new_opt_state)

        info['grad_norm'] = optax.global_norm(grads)
        info['update_norm'] = optax.global_norm(updates)
        info['param_norm'] = optax.global_norm(new_params)

        new_model_eps = target_update(self.model, self.model_eps, 1 - self.config['target_update_rate'])
        if self.config['target_update_rate'] == 1:
            new_model_eps = new_model
        new_trainer = self.replace(rng=new_rng, model=new_model, model_eps=new_model_eps)
        return new_trainer, info

    @partial(jax.jit, static_argnames=('cfg'))
    def call_model(self, images, t, labels, cfg=True, cfg_val=1.0):
        if self.config['t_conditioning'] == 0:
            t = jnp.zeros_like(t)
        if not cfg:
            return self.model_eps(images, t, labels, train=False, force_drop_ids=False)
        labels_uncond = jnp.ones(labels.shape, dtype=jnp.int32) * self.config['num_classes']  
        images_expanded = jnp.tile(images, (2, 1, 1, 1))
        t_expanded = jnp.tile(t, (2, ))
        labels_full = jnp.concatenate([labels, labels_uncond], axis=0)
        v_pred = self.model_eps(images_expanded, t_expanded, labels_full, train=False, force_drop_ids=False)
        v_label = v_pred[:images.shape[0]]
        v_uncond = v_pred[images.shape[0]:]
        return v_uncond + cfg_val * (v_label - v_uncond)

    @partial(jax.pmap, axis_name='data', in_axes=(0, 0, 0, 0), static_broadcasted_argnums=(4, 5))
    def call_model_pmap(self, images, t, labels, cfg=True, cfg_val=1.0):
        return self.call_model(images, t, labels, cfg=cfg, cfg_val=cfg_val)

def main(_):
    preset_dict = preset_configs[FLAGS.model.preset]
    for k, v in preset_dict.items():
        FLAGS.model[k] = v

    np.random.seed(FLAGS.seed)
    print("Using devices", jax.local_devices())
    device_count = len(jax.local_devices())
    global_device_count = jax.device_count()
    print("Device count", device_count)
    print("Global device count", global_device_count)
    denom = (global_device_count // device_count) if device_count and global_device_count else 1
    local_batch_size = max(1, FLAGS.batch_size // max(1, denom))
    print("Global Batch: ", FLAGS.batch_size)
    print("Node Batch: ", local_batch_size)
    print("Device Batch:", max(1, local_batch_size // max(1, device_count)))

    if jax.process_index() == 0:
        setup_wandb(FLAGS.model.to_dict(), **FLAGS.wandb)

    def get_dataset(is_train):
        print("Loading dataset")

        if FLAGS.coyo_stream_np:
            import coyo_stream_np as coyo_np
            local_bs = local_batch_size

            def numpy_iter():
                it = coyo_np.iter_coyo_batches(
                    dataset_id="kakaobrain/coyo-700m",
                    split="train",   
                    image_size=FLAGS.image_size,
                    batch_size=local_bs,
                    clip_min=0.30,
                    nsfw_max=0.50,
                    wm_max=0.50,
                    min_size=FLAGS.image_size,
                )
                for batch in it:
                    images = batch["image"]                         
                    labels = np.zeros((images.shape[0],), np.int32) 
                    yield images, labels
            return iter(numpy_iter())

        if tf is None or tfds is None:
            raise RuntimeError(
                "TensorFlow/TFDS not available. Either install TF/TFDS or run with --coyo_stream_np."
            )

        if 'imagenet' in FLAGS.dataset_name:
            def _prep_imagenet(data):
                image = data['image']
                min_side = tf.minimum(tf.shape(image)[0], tf.shape(image)[1])
                image = tf.image.resize_with_crop_or_pad(image, min_side, min_side)
                if 'imagenet256' in FLAGS.dataset_name:
                    image = tf.image.resize(image, (256, 256), antialias=True)
                elif 'imagenet128' in FLAGS.dataset_name:
                    image = tf.image.resize(image, (128, 128), antialias=True)
                else:
                    raise ValueError(f"Unknown dataset {FLAGS.dataset_name}")
                if is_train:
                    image = tf.image.random_flip_left_right(image)
                image = tf.cast(image, tf.float32) / 255.0
                image = (image - 0.5) / 0.5  
                return image, data['label']

            split = tfds.split_for_jax_process(
                'train' if (is_train or FLAGS.debug_overfit) else 'validation',
                drop_remainder=True
            )
            ds = tfds.load('imagenet2012', split=split)
            ds = ds.map(_prep_imagenet, num_parallel_calls=tf.data.AUTOTUNE)
            if FLAGS.debug_overfit:
                ds = ds.take(8).repeat().batch(local_batch_size, drop_remainder=True)
            else:
                ds = ds.shuffle(10_000, seed=42, reshuffle_each_iteration=True).repeat()
                ds = ds.batch(local_batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
            return iter(tfds.as_numpy(ds))

        elif FLAGS.dataset_name == 'cifar10':
            split = 'train' if is_train else 'test'
            ds = tfds.load('cifar10', split=split, as_supervised=True, shuffle_files=is_train)

            def _prep(x, y):
                x = tf.cast(x, tf.float32) / 127.5 - 1.0 
                if FLAGS.image_size != 32:
                    x = tf.image.resize(x, [FLAGS.image_size, FLAGS.image_size], method='bilinear')
                return x, tf.cast(y, tf.int32)

            ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
            if is_train and not FLAGS.debug_overfit:
                ds = ds.shuffle(10_000, seed=42, reshuffle_each_iteration=True)
            ds = ds.repeat()
            if FLAGS.debug_overfit:
                ds = ds.take(8)
            ds = ds.batch(local_batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
            return iter(tfds.as_numpy(ds))

        elif FLAGS.dataset_name == 'celebahq256':
            def _prep_celeb(data):
                image = tf.cast(data['image'], tf.float32) / 255.0
                image = (image - 0.5) / 0.5 
                return image, data['label']

            ds = tfds.load('celebahq256', split='train')
            ds = ds.map(_prep_celeb, num_parallel_calls=tf.data.AUTOTUNE)
            ds = ds.shuffle(10_000, seed=42, reshuffle_each_iteration=True).repeat()
            ds = ds.batch(local_batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
            return iter(tfds.as_numpy(ds))

        else:
            raise ValueError(f"Unknown dataset {FLAGS.dataset_name}")

    dataset = get_dataset(is_train=True)
    dataset_valid = get_dataset(is_train=False)
    example_obs, example_labels = next(dataset)
    example_obs = example_obs[:1]

    if FLAGS.model.use_stable_vae:
        vae = StableVAE.create()
        example_obs = vae.encode(jax.random.PRNGKey(0), example_obs)
        vae_rng = flax.jax_utils.replicate(jax.random.PRNGKey(42))
        vae_encode_pmap = jax.pmap(vae.encode)
        vae_decode = jax.jit(vae.decode)
        vae_decode_pmap = jax.pmap(vae.decode)

    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, param_key, dropout_key = jax.random.split(rng, 3)

    try:
        print("Total Memory on device:",
              float(jax.local_devices()[0].memory_stats()['bytes_limit']) / 1024**3, "GB")
    except Exception:
        pass

    FLAGS.model.image_channels = example_obs.shape[-1]
    FLAGS.model.image_size = example_obs.shape[1]
    dit_args = {
        'patch_size': FLAGS.model['patch_size'],
        'hidden_size': FLAGS.model['hidden_size'],
        'depth': FLAGS.model['depth'],
        'num_heads': FLAGS.model['num_heads'],
        'mlp_ratio': FLAGS.model['mlp_ratio'],
        'class_dropout_prob': FLAGS.model['class_dropout_prob'],
        'num_classes': FLAGS.model['num_classes'],
    }
    model_def = DiT(**dit_args)

    example_t = jnp.zeros((1, ))
    example_label = jnp.zeros((1, ), dtype=jnp.int32)
    model_rngs = {'params': param_key, 'label_dropout': dropout_key}
    params = model_def.init(model_rngs, example_obs, example_t, example_label)['params']
    print("Total num of parameters:", sum(x.size for x in jax.tree_util.tree_leaves(params)))

    tx = optax.adam(learning_rate=FLAGS.model['lr'], b1=FLAGS.model['beta1'], b2=FLAGS.model['beta2'])
    model_ts = TrainState.create(model_def, params, tx=tx)
    model_ts_eps = TrainState.create(model_def, params)  
    model = FlowTrainer(rng, model_ts, model_ts_eps, FLAGS.model)

    if FLAGS.load_dir is not None:
        cp = Checkpoint(FLAGS.load_dir)
        model = cp.load_model(model)
        print("Loaded model with step", model.model.step)
        del cp

    if FLAGS.fid_stats is not None:
        from utils.fid import get_fid_network, fid_from_stats
        get_fid_activations = get_fid_network()
        truth_fid_stats = np.load(FLAGS.fid_stats)

    model = flax.jax_utils.replicate(model, devices=jax.local_devices())
    model = model.replace(rng=jax.random.split(rng, len(jax.local_devices())))
    try:
        jax.debug.visualize_array_sharding(model.model.params['FinalLayer_0']['Dense_0']['bias'])
    except Exception:
        pass

    valid_images_small, valid_labels_small = next(dataset_valid)
    valid_images_small = valid_images_small[:device_count, None]
    valid_labels_small = valid_labels_small[:device_count, None]

    visualize_labels = example_labels.reshape((device_count, -1, *example_labels.shape[1:]))[:, 0:1]

    if 'imagenet' in FLAGS.dataset_name:
        imagenet_labels = open('data/imagenet_labels.txt').read().splitlines()
    else:
        imagenet_labels = ["label"] * (FLAGS.model.num_classes + 1)

    if FLAGS.model.use_stable_vae:
        valid_images_small = vae_encode_pmap(vae_rng, valid_images_small)

    def eval_model():
        valid_images, valid_labels = next(dataset_valid)
        valid_images = valid_images.reshape((len(jax.local_devices()), -1, *valid_images.shape[1:]))
        valid_labels = valid_labels.reshape((len(jax.local_devices()), -1, *valid_labels.shape[1:]))
        if FLAGS.model.use_stable_vae:
            valid_images = vae_encode_pmap(vae_rng, valid_images)
        _, valid_update_info = model.update(valid_images, valid_labels)
        valid_update_info = jax.tree_util.tree_map(lambda x: x.mean(), valid_update_info)
        valid_metrics = {f'validation/{k}': v for k, v in valid_update_info.items()}
        if jax.process_index() == 0:
            wandb.log(valid_metrics, step=i)

        def process_img(img):
            if FLAGS.model.use_stable_vae:
                img = vae_decode(img[None])[0]
            img = img * 0.5 + 0.5
            img = jnp.clip(img, 0, 1)
            return np.array(img)

        mse_total = []
        for tstep in range(11):
            key = jax.random.PRNGKey(42)
            t = tstep / 10
            t_full = jnp.full((batch_images.shape), t)
            t_vector = jnp.full((batch_images.shape[0], batch_images.shape[1]), t)
            eps = jax.random.normal(key, batch_images.shape)
            x_t = get_x_t(batch_images, eps, t_full)
            v = get_v(batch_images, eps)
            pred_v = model.call_model_pmap(x_t, t_vector, batch_labels, False, 0.0)
            mse_loss = jnp.mean((v - pred_v) ** 2)
            mse_total.append(mse_loss)
            if jax.process_index() == 0:
                wandb.log({f'training_loss_t/{t}': mse_loss}, step=i)
        mse_total = jnp.array(mse_total[1:-1])
        if jax.process_index() == 0:
            wandb.log({'training_loss_t/mean': mse_total.mean()}, step=i)

        mse_total = []
        for tstep in range(11):
            key = jax.random.PRNGKey(42)
            t = tstep / 10
            t_full = jnp.full((valid_images.shape), t)
            t_vector = jnp.full((valid_images.shape[0], valid_images.shape[1]), t)
            eps = jax.random.normal(key, valid_images.shape)
            x_t = get_x_t(valid_images, eps, t_full)
            v = get_v(valid_images, eps)
            pred_v = model.call_model_pmap(x_t, t_vector, valid_labels, False, 0.0)
            mse_loss = jnp.mean((v - pred_v) ** 2)
            mse_total.append(mse_loss)
            if jax.process_index() == 0:
                wandb.log({f'validation_loss_t/{t}': mse_loss}, step=i)
        mse_total = jnp.array(mse_total[1:-1])
        if jax.process_index() == 0:
            wandb.log({'validation_loss_t/mean': mse_total.mean()}, step=i)

        key = jax.random.PRNGKey(42 + jax.process_index() + i)
        eps = jax.random.normal(key, valid_images_small.shape)

        sampling_steps = max(int(FLAGS.model.denoise_timesteps), 128 if i < 10000 else 256)
        delta_t = 1.0 / sampling_steps

        cfg_list = [0.0, 1.0, 2.0, 4.0] if i < 10000 else [0.0, 2.0, 4.0, 6.0, 8.0]

        for cfg_scale in cfg_list:
            x = eps
            frames = []

            for ti in range(sampling_steps):
                t = ti / sampling_steps
                t_vector = jnp.full((x.shape[0], x.shape[1]), t)
                v = model.call_model_pmap(x, t_vector, visualize_labels, True, cfg_scale)
                x = x + v * delta_t

        key = jax.random.PRNGKey(42 + jax.process_index() + i)
        eps = jax.random.normal(key, valid_images_small.shape)


        sampling_steps = max(int(FLAGS.model.denoise_timesteps), 128 if i < 10000 else 256)
        delta_t = 1.0 / sampling_steps

        cfg_list = [0.0, 1.0, 2.0, 4.0] if i < 10000 else [0.0, 2.0, 4.0, 6.0, 8.0]

        for cfg_scale in cfg_list:
            x = eps
            frames = []

            for ti in range(sampling_steps):
                t = ti / sampling_steps
                t_vector = jnp.full((x.shape[0], x.shape[1]), t)
                v = model.call_model_pmap(x, t_vector, visualize_labels, True, cfg_scale)
                x = x + v * delta_t

                if sampling_steps < 8 or ti % max(1, sampling_steps // 8) == 0 or ti == sampling_steps - 1:
                    frames.append(np.array(x))

            all_x = np.stack(frames, axis=2) 
            all_x = all_x[:, :, -min(8, all_x.shape[2]):]

            if jax.process_index() == 0:
                steps_to_show = all_x.shape[2]
                dev_to_show = min(8, all_x.shape[0])

                fig, axs = plt.subplots(steps_to_show, dev_to_show,
                                        figsize=(dev_to_show * 3.5, steps_to_show * 3.5))
                axs = np.array(axs).reshape(steps_to_show, dev_to_show)

                for di in range(dev_to_show):
                    for ti in range(steps_to_show):
                        axs[ti, di].imshow(process_img(all_x[di, 0, ti]), vmin=0, vmax=1)
                        axs[ti, di].axis('off')

                wandb.log({f'sample_cfg_{cfg_scale}': wandb.Image(fig)}, step=i)

    
                import os
                os.makedirs("media/images", exist_ok=True)
                out_path = f"media/images/samples_cfg{cfg_scale}_step{i}.png"
                fig.savefig(out_path, bbox_inches="tight")
                plt.close(fig)
                if sampling_steps < 8 or ti % max(1, sampling_steps // 8) == 0 or ti == sampling_steps - 1:
                    frames.append(np.array(x))

            all_x = np.stack(frames, axis=2) 
            
            all_x = all_x[:, :, -min(8, all_x.shape[2]):]

            if jax.process_index() == 0:
                steps_to_show = all_x.shape[2]
                dev_to_show = min(8, all_x.shape[0])

                fig, axs = plt.subplots(steps_to_show, dev_to_show,
                                        figsize=(dev_to_show * 3.5, steps_to_show * 3.5))
                axs = np.array(axs).reshape(steps_to_show, dev_to_show)

                for di in range(dev_to_show):
                    for ti in range(steps_to_show):
                        axs[ti, di].imshow(process_img(all_x[di, 0, ti]), vmin=0, vmax=1)
                        axs[ti, di].axis('off')

            
                wandb.log({f'sample_cfg_{cfg_scale}': wandb.Image(fig)}, step=i)

                
                import os
                os.makedirs("media/images", exist_ok=True)
                out_path = f"media/images/samples_cfg{cfg_scale}_step{i}.png"
                fig.savefig(out_path, bbox_inches="tight")
                plt.close(fig)

        key = jax.random.PRNGKey(42 + jax.process_index() + i)
        eps = jax.random.normal(key, valid_images_small.shape)
        for denoise_timesteps in [1, 4, 32]:
            x = eps
            for ti in range(denoise_timesteps):
                t = ti / denoise_timesteps
                t_vector = jnp.full((x.shape[0], x.shape[1]), t)
                v = model.call_model_pmap(x, t_vector, visualize_labels, True, FLAGS.model.cfg_scale)
                x = x + v * (1.0 / max(1, denoise_timesteps))
            if jax.process_index() == 0:
                rows = min(8, x.shape[0])
                cols = min(8, x.shape[1])
                fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
                axs = np.array(axs)
                if axs.ndim == 0:
                    axs = axs.reshape(1, 1)
                elif axs.ndim == 1:
                    if cols == 1:
                        axs = axs.reshape(rows, 1)
                    else:
                        axs = axs.reshape(1, cols)
                for r in range(rows):
                    for c in range(cols):
                        axs[r, c].imshow(process_img(x[r, c]), vmin=0, vmax=1)
                        axs[r, c].axis('off')
                wandb.log({f'sample_N/{denoise_timesteps}': wandb.Image(fig)}, step=i)
                plt.close(fig)

        if FLAGS.fid_stats is not None:
            activations = []
            valid_images_shape = valid_images.shape
            for fid_it in range(4096 // FLAGS.batch_size):
                _, valid_labels = next(dataset_valid)
                valid_labels = valid_labels.reshape((len(jax.local_devices()), -1, *valid_labels.shape[1:]))

                key = jax.random.PRNGKey(42 + fid_it)
                x = jax.random.normal(key, valid_images_shape)
                for ti in range(FLAGS.model.denoise_timesteps):
                    t = ti / FLAGS.model.denoise_timesteps
                    t_vector = jnp.full((x.shape[0], x.shape[1]), t)
                    if FLAGS.model.cfg_scale == -1:
                        v = model.call_model_pmap(x, t_vector, valid_labels, False, 0.0)
                    else:
                        v = model.call_model_pmap(x, t_vector, valid_labels, True, FLAGS.model.cfg_scale)
                    x = x + v * delta_t
                if FLAGS.model.use_stable_vae:
                    x = vae_decode_pmap(x)
                x = jax.image.resize(x, (x.shape[0], x.shape[1], 299, 299, 3), method='bilinear', antialias=False)
                x = 2 * x - 1
                acts = get_fid_activations(x)[..., 0, 0, :]  
                acts = jax.pmap(lambda z: jax.lax.all_gather(z, 'i', axis=0), axis_name='i')(acts)[0]
                activations.append(np.array(acts))
            if jax.process_index() == 0:
                activations = np.concatenate(activations, axis=0).reshape((-1, activations.shape[-1]))
                mu1 = np.mean(activations, axis=0)
                sigma1 = np.cov(activations, rowvar=False)
                fid = fid_from_stats(mu1, sigma1, truth_fid_stats['mu'], truth_fid_stats['sigma'])
                wandb.log({'fid': fid}, step=i)

        del valid_images, valid_labels
        print("Finished all the eval stuff")

    for i in tqdm.tqdm(range(1, FLAGS.max_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if not FLAGS.debug_overfit or i == 1:
            batch_images, batch_labels = next(dataset)
            batch_images = batch_images.reshape((len(jax.local_devices()), -1, *batch_images.shape[1:]))
            batch_labels = batch_labels.reshape((len(jax.local_devices()), -1, *batch_labels.shape[1:]))
            if FLAGS.model.use_stable_vae:
                batch_images = vae_encode_pmap(vae_rng, batch_images)

        model, update_info = model.update(batch_images, batch_labels)

        if i % FLAGS.log_interval == 0:
            update_info = jax.tree_util.tree_map(lambda x: np.array(x), update_info)
            update_info = jax.tree_util.tree_map(lambda x: x.mean(), update_info)
            if jax.process_index() == 0:
                wandb.log({f'training/{k}': v for k, v in update_info.items()}, step=i)

        if i % FLAGS.eval_interval == 0 or i == 1000:
            eval_model()

        if i % FLAGS.save_interval == 0 and FLAGS.save_dir is not None and jax.process_index() == 0:
            model_single = flax.jax_utils.unreplicate(model)
            cp = Checkpoint(FLAGS.save_dir, parallel=False)
            cp.set_model(model_single)
            cp.save()
            del cp, model_single

if __name__ == '__main__':
    app.run(main)
