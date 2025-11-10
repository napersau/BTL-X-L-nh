from __future__ import annotations
import os, argparse, tensorflow as tf

def main(args):
    model = tf.keras.models.load_model(args.model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if args.quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(args.out, 'wb') as f:
        f.write(tflite_model)
    print(f'Saved TFLite model to: {args.out}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--quantize', action='store_true', help='Enable post-training dynamic range quantization')
    args = parser.parse_args()
    main(args)
