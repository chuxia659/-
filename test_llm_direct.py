import os
import sys

print("===== TESTING Qwen3-0.6B-Q8_0.gguf MODEL =====")

# Step 1: Check model file
model_path = os.path.join("models", "Qwen3-0.6B-Q8_0.gguf")
print(f"\nStep 1: Checking model file at {model_path}")
if os.path.exists(model_path):
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"✓ Model file exists. Size: {size_mb:.2f} MB")
else:
    print(f"✗ Model file NOT found at {model_path}")
    sys.exit(1)

# Step 2: Try to import llama_cpp
print("\nStep 2: Importing llama_cpp...")
try:
    from llama_cpp import Llama
    print("✓ llama_cpp imported successfully")
except ImportError as e:
    print(f"✗ Failed to import llama_cpp: {str(e)}")
    sys.exit(1)

# Step 3: Try to load the model with minimal parameters
print("\nStep 3: Loading model...")
try:
    # Use minimal parameters for testing
    llm = Llama(
        model_path=model_path,
        n_ctx=512,
        n_gpu_layers=0,
        verbose=True
    )
    print("✓ Model loaded successfully!")
    
    # Step 4: Test basic functionality
    print("\nStep 4: Testing basic functionality...")
    try:
        tokens = llm.tokenize(b"Hello world")
        print(f"✓ Tokenization test passed: {tokens}")
        
        # Step 5: Test generation
        print("\nStep 5: Testing text generation...")
        try:
            output = llm.create_completion(
                prompt="Hello, who are you?",
                max_tokens=30,
                temperature=0.7
            )
            response = output['choices'][0]['text'].strip()
            print(f"✓ Generation test passed!")
            print(f"Response: {response}")
            print("\n🎉 ALL TESTS PASSED! Qwen3-0.6B-Q8_0.gguf can be used as main model.")
            sys.exit(0)
            
        except Exception as gen_e:
            print(f"✗ Generation test failed: {type(gen_e).__name__} - {str(gen_e)}")
            import traceback
            traceback.print_exc()
            
    except Exception as token_e:
        print(f"✗ Tokenization test failed: {type(token_e).__name__} - {str(token_e)}")
        
    sys.exit(1)
    
    
except Exception as load_e:
    print(f"✗ Model loading failed: {type(load_e).__name__} - {str(load_e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)