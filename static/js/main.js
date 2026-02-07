document.addEventListener('DOMContentLoaded', () => {
    const generateBtn = document.getElementById('generate-btn');
    const imageContainer = document.getElementById('image-container');
    const loader = document.getElementById('loader');
    const statusText = document.getElementById('status-text');

    generateBtn.addEventListener('click', async () => {
        const selectedDigit = document.querySelector('input[name="digit"]:checked').value;
        
        // UI State: Loading
        imageContainer.classList.add('hidden');
        loader.classList.remove('hidden');
        generateBtn.disabled = true;
        statusText.innerText = `Generating digit ${selectedDigit}...`;

        try {
            const response = await fetch('/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ label: selectedDigit })
            });

            const data = await response.json();

            if (data.image) {
                // UI State: Success
                imageContainer.innerHTML = `<img src="data:image/png;base64,${data.image}" alt="Generated Digit ${data.label}">`;
                statusText.innerText = `Digit ${selectedDigit} generated successfully!`;
            } else if (data.error) {
                // UI State: Error from server
                imageContainer.innerHTML = `<div class="placeholder"><span class="icon">❌</span><p>${data.error}</p></div>`;
                statusText.innerText = 'Error generating digit';
            }
        } catch (error) {
            console.error('Error:', error);
            imageContainer.innerHTML = `<div class="placeholder"><span class="icon">⚠️</span><p>Connection Error</p></div>`;
            statusText.innerText = 'Failed to connect to server';
        } finally {
            loader.classList.add('hidden');
            imageContainer.classList.remove('hidden');
            generateBtn.disabled = false;
        }
    });
});
