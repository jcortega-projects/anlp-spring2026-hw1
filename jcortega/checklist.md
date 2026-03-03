## Assignment Checklist

### Setup & Environment
- [x] Run `bash setup.sh` successfully
- [x] Verify model weights downloaded (stories42M.pt)

### Core Implementation
- [x] **llama.py**
- [x] **rope.py**
- [x] **optimizer.py**
- [x] **addition_data_generation.py**
- [x] **addition_run.py**

### Testing & Validation
- [x] Pass `python sanity_check.py` ## Run this for causal mask 
- [x] Pass `python optimizer_test.py` 
- [x] Pass `python rope_test.py` 
- [x] Generate coherent text with `python run_llama.py --option generate`
- [x] Complete SST zero-shot prompting
- [x] Complete CFIMDB zero-shot prompting  
- [x] Complete data generation for addition llama.
- [x] Complete five abalations. 
- [x] Achieve target accuracy 100% using a very tiny llama. 
- [x] Train your best model 

### Advanced Features (Optional - A+)
- [x] Create the tiniest adding llama. 

### Submission Preparation
- [x] Generate all required output files
- [x] Validate submission with `python prepare_submit.py /path/to/project/ ANDREWID`
- [x] Verify file size < 15MB
- [x] Create zip file with proper ANDREWID structure
- [x] Include optional report and feedback files
- [x] Final submission check before Canvas upload