#!/usr/bin/env python3
"""
Predict and evaluate using a trained model on LMDB test set.

Loads images from data_lmdb/test_set and predicts using a model checkpoint.
Computes Character Error Rate (CER) and Word Error Rate (WER).

Usage:
  cd deep-text-recognition-benchmark
  python predict_own.py \\
    --test_data data_lmdb/test_set \\
    --saved_model done_models/best_norm_80_percent.pth \\
    --Transformation TPS \\
    --FeatureExtraction ResNet \\
    --SequenceModeling BiLSTM \\
    --Prediction Attn \\
    --batch_max_length 100 \\
    --imgH 64 --imgW 800 \\
    --PAD --sensitive
"""
import os
import sys
import time
import argparse
import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.nn.functional as F
from nltk.metrics.distance import edit_distance

from utils import CTCLabelConverter, AttnLabelConverter, Averager
from dataset import hierarchical_dataset, AlignCollate
from model import Model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def calculate_cer_wer(predictions, ground_truths):
    """
    Calculate Character Error Rate (CER) and Word Error Rate (WER).
    
    CER = sum(edit_distance(pred, gt)) / sum(len(gt))
    WER = number of incorrect words / total number of words
    """
    total_char_edits = 0
    total_chars = 0
    total_words = 0
    incorrect_words = 0
    
    for pred, gt in zip(predictions, ground_truths):
        # Character Error Rate
        char_edits = edit_distance(pred, gt)
        total_char_edits += char_edits
        total_chars += len(gt)
        
        # Word Error Rate (exact match)
        total_words += 1
        if pred != gt:
            incorrect_words += 1
    
    cer = (total_char_edits / total_chars * 100) if total_chars > 0 else 0
    wer = (incorrect_words / total_words * 100) if total_words > 0 else 0
    
    return cer, wer


def predict_and_evaluate(model, criterion, test_loader, converter, opt):
    """
    Run prediction on test set and calculate metrics.
    """
    print('=' * 80)
    print('Starting prediction and evaluation...')
    print('=' * 80)
    
    model.eval()
    
    n_correct = 0
    norm_ED = 0
    length_of_data = 0
    infer_time = 0
    valid_loss_avg = Averager()
    
    all_predictions = []
    all_ground_truths = []
    all_filenames = []
    
    with torch.no_grad():
        for i, batch_data in enumerate(test_loader):
            # Handle both old format (2-tuple) and new format (3-tuple with filenames)
            if len(batch_data) == 3:
                image_tensors, labels, filenames = batch_data
            else:
                image_tensors, labels = batch_data
                filenames = [f'sample_{i * opt.batch_size + j:06d}' for j in range(len(labels))]
            
            batch_size = image_tensors.size(0)
            length_of_data += batch_size
            image = image_tensors.to(device)
            
            # For max length prediction
            length_for_pred = torch.IntTensor([opt.batch_max_length] * batch_size).to(device)
            text_for_pred = torch.LongTensor(batch_size, opt.batch_max_length + 1).fill_(0).to(device)
            
            text_for_loss, length_for_loss = converter.encode(labels, batch_max_length=opt.batch_max_length)
            
            start_time = time.time()
            if 'CTC' in opt.Prediction:
                preds = model(image, text_for_pred)
                forward_time = time.time() - start_time
                
                # Calculate loss
                preds_size = torch.IntTensor([preds.size(1)] * batch_size)
                if opt.baiduCTC:
                    cost = criterion(preds.permute(1, 0, 2), text_for_loss, preds_size, length_for_loss) / batch_size
                else:
                    cost = criterion(preds.log_softmax(2).permute(1, 0, 2), text_for_loss, preds_size, length_for_loss)
                
                # Decode predictions
                if opt.baiduCTC:
                    _, preds_index = preds.max(2)
                    preds_index = preds_index.view(-1)
                else:
                    _, preds_index = preds.max(2)
                preds_str = converter.decode(preds_index.data, preds_size.data)
            
            else:  # Attention-based
                preds = model(image, text_for_pred, is_train=False)
                forward_time = time.time() - start_time
                
                preds = preds[:, :text_for_loss.shape[1] - 1, :]
                target = text_for_loss[:, 1:]  # without [GO] Symbol
                cost = criterion(preds.contiguous().view(-1, preds.shape[-1]), target.contiguous().view(-1))
                
                # Decode predictions
                _, preds_index = preds.max(2)
                preds_str = converter.decode(preds_index, length_for_pred)
                labels = converter.decode(text_for_loss[:, 1:], length_for_loss)
            
            infer_time += forward_time
            valid_loss_avg.add(cost)
            
            # Process predictions and ground truths
            for gt, pred, fname in zip(labels, preds_str, filenames):
                if 'Attn' in opt.Prediction:
                    gt = gt[:gt.find('[s]')] if '[s]' in gt else gt
                    pred_EOS = pred.find('[s]')
                    pred = pred[:pred_EOS] if pred_EOS != -1 else pred
                
                # Apply sensitivity and filtering if needed
                if opt.sensitive and opt.data_filtering_off:
                    pred = pred.lower()
                    gt = gt.lower()
                    alphanumeric_case_insensitve = '0123456789abcdefghijklmnopqrstuvwxyz'
                    out_of_alphanumeric_case_insensitve = f'[^{alphanumeric_case_insensitve}]'
                    import re
                    pred = re.sub(out_of_alphanumeric_case_insensitve, '', pred)
                    gt = re.sub(out_of_alphanumeric_case_insensitve, '', gt)
                
                all_predictions.append(pred)
                all_ground_truths.append(gt)
                all_filenames.append(fname)
                
                # Calculate accuracy
                if pred == gt:
                    n_correct += 1
                
                # Normalized Edit Distance (ICDAR2019)
                if len(gt) == 0 or len(pred) == 0:
                    norm_ED += 0
                elif len(gt) > len(pred):
                    norm_ED += 1 - edit_distance(pred, gt) / len(gt)
                else:
                    norm_ED += 1 - edit_distance(pred, gt) / len(pred)
            
            # Print progress
            if (i + 1) % 10 == 0 or (i + 1) == len(test_loader):
                print(f'Processing: [{i + 1}/{len(test_loader)}] batches')
    
    # Calculate metrics
    accuracy = n_correct / float(length_of_data) * 100
    norm_ED = norm_ED / float(length_of_data)
    avg_infer_time = (infer_time / length_of_data * 1000) if length_of_data > 0 else 0
    
    # Calculate CER and WER
    cer, wer = calculate_cer_wer(all_predictions, all_ground_truths)
    
    # Print results
    print('=' * 80)
    print('EVALUATION RESULTS')
    print('=' * 80)
    print(f'Total samples:           {length_of_data}')
    print(f'Correct predictions:     {n_correct}')
    print(f'Accuracy:                {accuracy:.2f}%')
    print(f'Normalized Edit Distance: {norm_ED:.4f}')
    print(f'Character Error Rate:    {cer:.2f}%')
    print(f'Word Error Rate:         {wer:.2f}%')
    print(f'Average inference time:  {avg_infer_time:.2f} ms/image')
    print('=' * 80)
    
    # Save detailed results to file
    model_name = os.path.basename(opt.saved_model).replace(".pth", "")
    
    # Create predict_log directory
    log_dir = 'predict_log'
    os.makedirs(log_dir, exist_ok=True)
    
    result_file = os.path.join(log_dir, f'prediction_results_{model_name}.txt')
    
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write('=' * 80 + '\n')
        f.write('PREDICTION RESULTS\n')
        f.write('=' * 80 + '\n')
        f.write(f'Model: {opt.saved_model}\n')
        f.write(f'Test data: {opt.test_data}\n')
        f.write(f'Total samples: {length_of_data}\n')
        f.write(f'Correct predictions: {n_correct}\n')
        f.write(f'Accuracy: {accuracy:.2f}%\n')
        f.write(f'Normalized Edit Distance: {norm_ED:.4f}\n')
        f.write(f'Character Error Rate: {cer:.2f}%\n')
        f.write(f'Word Error Rate: {wer:.2f}%\n')
        f.write(f'Average inference time: {avg_infer_time:.2f} ms/image\n')
        f.write('=' * 80 + '\n\n')
        
        # Write sample predictions (first 100)
        f.write('SAMPLE PREDICTIONS (first 100):\n')
        f.write('=' * 80 + '\n')
        for idx, (pred, gt, fname) in enumerate(zip(all_predictions[:100], all_ground_truths[:100], all_filenames[:100])):
            match = '✓' if pred == gt else '✗'
            f.write(f'{idx + 1:4d}. {match} | File: {fname}\n')
            f.write(f'       GT:   {gt}\n')
            f.write(f'       Pred: {pred}\n\n')
    
    print(f'Detailed results saved to: {result_file}')
    
    # Save detailed analysis if flag is set
    if opt.save_detailed:
        # Save all predictions
        all_file = os.path.join(log_dir, f'all_predictions_{model_name}.txt')
        with open(all_file, 'w', encoding='utf-8') as f:
            f.write('ALL PREDICTIONS\n')
            f.write('=' * 80 + '\n')
            for idx, (pred, gt, fname) in enumerate(zip(all_predictions, all_ground_truths, all_filenames)):
                match = '✓' if pred == gt else '✗'
                char_err = edit_distance(pred, gt)
                f.write(f'{idx + 1:6d}. {match} | CharErr: {char_err:3d}\n')
                f.write(f'        File: {fname}\n')
                f.write(f'        GT:   {gt}\n')
                f.write(f'        Pred: {pred}\n\n')
        print(f'All predictions saved to: {all_file}')
        
        # Save correct predictions only
        correct_file = os.path.join(log_dir, f'correct_predictions_{model_name}.txt')
        correct_count = 0
        with open(correct_file, 'w', encoding='utf-8') as f:
            f.write('CORRECT PREDICTIONS\n')
            f.write('=' * 80 + '\n')
            for idx, (pred, gt, fname) in enumerate(zip(all_predictions, all_ground_truths, all_filenames)):
                if pred == gt:
                    correct_count += 1
                    f.write(f'{correct_count:6d}. Sample {idx + 1:6d}\n')
                    f.write(f'        File: {fname}\n')
                    f.write(f'        Text: {gt}\n\n')
        print(f'Correct predictions ({n_correct}) saved to: {correct_file}')
        
        # Save incorrect predictions only
        incorrect_file = os.path.join(log_dir, f'incorrect_predictions_{model_name}.txt')
        incorrect_count = 0
        with open(incorrect_file, 'w', encoding='utf-8') as f:
            f.write('INCORRECT PREDICTIONS\n')
            f.write('=' * 80 + '\n')
            for idx, (pred, gt, fname) in enumerate(zip(all_predictions, all_ground_truths, all_filenames)):
                if pred != gt:
                    incorrect_count += 1
                    char_err = edit_distance(pred, gt)
                    f.write(f'{incorrect_count:6d}. Sample {idx + 1:6d} | CharErr: {char_err:3d}\n')
                    f.write(f'        File: {fname}\n')
                    f.write(f'        GT:   {gt}\n')
                    f.write(f'        Pred: {pred}\n\n')
        print(f'Incorrect predictions ({length_of_data - n_correct}) saved to: {incorrect_file}')
        
        # Character-level error analysis
        if opt.show_char_errors:
            char_errors_file = os.path.join(log_dir, f'character_errors_{model_name}.txt')
            with open(char_errors_file, 'w', encoding='utf-8') as f:
                f.write('CHARACTER-LEVEL ERROR ANALYSIS\n')
                f.write('=' * 80 + '\n\n')
                for idx, (pred, gt, fname) in enumerate(zip(all_predictions, all_ground_truths, all_filenames)):
                    if pred != gt:
                        f.write(f'Sample {idx + 1}:\n')
                        f.write(f'  File: {fname}\n')
                        f.write(f'  GT:   "{gt}"\n')
                        f.write(f'  Pred: "{pred}"\n')
                        
                        # Character-by-character comparison
                        max_len = max(len(gt), len(pred))
                        f.write('  Pos:  ')
                        for i in range(max_len):
                            f.write(f'{i:3d} ')
                        f.write('\n')
                        
                        f.write('  GT:   ')
                        for char in gt:
                            f.write(f'{char:^3s} ')
                        f.write('\n')
                        
                        f.write('  Pred: ')
                        for char in pred:
                            f.write(f'{char:^3s} ')
                        f.write('\n')
                        
                        f.write('  Diff: ')
                        for i in range(max_len):
                            gt_char = gt[i] if i < len(gt) else ''
                            pred_char = pred[i] if i < len(pred) else ''
                            if gt_char == pred_char:
                                f.write('  ✓ ')
                            else:
                                f.write('  ✗ ')
                        f.write('\n\n')
            print(f'Character-level error analysis saved to: {char_errors_file}')
    
    return accuracy, norm_ED, cer, wer


def main(opt):
    """Main function to run prediction and evaluation."""
    
    # Setup converter
    if 'CTC' in opt.Prediction:
        converter = CTCLabelConverter(opt.character)
    else:
        converter = AttnLabelConverter(opt.character)
    opt.num_class = len(converter.character)
    
    # Setup model
    if opt.rgb:
        opt.input_channel = 3
    model = Model(opt)
    print('Model configuration:')
    print(f'  Input size: {opt.imgH} x {opt.imgW}')
    print(f'  Transformation: {opt.Transformation}')
    print(f'  Feature Extraction: {opt.FeatureExtraction}')
    print(f'  Sequence Modeling: {opt.SequenceModeling}')
    print(f'  Prediction: {opt.Prediction}')
    print(f'  Num classes: {opt.num_class}')
    
    model = torch.nn.DataParallel(model).to(device)
    
    # Load model weights
    print(f'\nLoading model from: {opt.saved_model}')
    if not os.path.exists(opt.saved_model):
        print(f'ERROR: Model file not found: {opt.saved_model}')
        sys.exit(1)
    
    model.load_state_dict(torch.load(opt.saved_model, map_location=device))
    print('Model loaded successfully!')
    
    # Setup loss criterion
    if 'CTC' in opt.Prediction:
        criterion = torch.nn.CTCLoss(zero_infinity=True).to(device)
    else:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=0).to(device)
    
    # Load test data
    print(f'\nLoading test data from: {opt.test_data}')
    if not os.path.exists(opt.test_data):
        print(f'ERROR: Test data path not found: {opt.test_data}')
        sys.exit(1)
    
    AlignCollate_test = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD)
    test_dataset, test_dataset_log = hierarchical_dataset(root=opt.test_data, opt=opt)
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=int(opt.workers),
        collate_fn=AlignCollate_test,
        pin_memory=True
    )
    
    print(test_dataset_log)
    print(f'Number of test samples: {len(test_dataset)}')
    
    # Run prediction and evaluation
    predict_and_evaluate(model, criterion, test_loader, converter, opt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict and evaluate on test LMDB dataset')
    
    # Data
    parser.add_argument('--test_data', default='data_lmdb/test_set', help='Path to test LMDB dataset')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--batch_size', type=int, default=64, help='Input batch size')
    
    # Model
    parser.add_argument('--saved_model', default='done_models/best_norm_80_percent.pth', 
                        help='Path to saved model checkpoint')
    
    # Data processing
    parser.add_argument('--batch_max_length', type=int, default=100, help='Maximum label length')
    parser.add_argument('--imgH', type=int, default=64, help='Height of input image')
    parser.add_argument('--imgW', type=int, default=800, help='Width of input image')
    parser.add_argument('--rgb', action='store_true', help='Use RGB input')
    parser.add_argument('--character', type=str, 
                        default=' aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~',
                        help='Character label set')
    parser.add_argument('--sensitive', action='store_true', help='Case sensitive mode')
    parser.add_argument('--PAD', action='store_true', help='Keep ratio then pad for image resize')
    parser.add_argument('--data_filtering_off', action='store_true', help='Disable data filtering')
    parser.add_argument('--baiduCTC', action='store_true', help='Use Baidu CTC')
    
    # Output control
    parser.add_argument('--save_detailed', action='store_true', 
                        help='Save detailed prediction results including all predictions, correct/incorrect splits')
    parser.add_argument('--show_char_errors', action='store_true', 
                        help='Show character-level error analysis (requires --save_detailed)')
    
    # Model architecture
    parser.add_argument('--Transformation', type=str, default='TPS', help='Transformation stage: None|TPS')
    parser.add_argument('--FeatureExtraction', type=str, default='ResNet', 
                        help='Feature extraction stage: VGG|RCNN|ResNet')
    parser.add_argument('--SequenceModeling', type=str, default='BiLSTM', 
                        help='Sequence modeling stage: None|BiLSTM')
    parser.add_argument('--Prediction', type=str, default='Attn', help='Prediction stage: CTC|Attn')
    parser.add_argument('--num_fiducial', type=int, default=20, help='Number of fiducial points for TPS-STN')
    parser.add_argument('--input_channel', type=int, default=1, help='Number of input channels')
    parser.add_argument('--output_channel', type=int, default=512, help='Number of output channels')
    parser.add_argument('--hidden_size', type=int, default=256, help='Size of LSTM hidden state')
    
    opt = parser.parse_args()
    
    # Setup CUDA
    cudnn.benchmark = True
    cudnn.deterministic = True
    opt.num_gpu = torch.cuda.device_count()
    
    print(f'Using device: {device}')
    print(f'Number of GPUs: {opt.num_gpu}')
    
    main(opt)
