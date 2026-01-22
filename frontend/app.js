// frontend/app.js

const API_BASE = "http://127.0.0.1:8000";
let currentTrainingTaskId = null;
let trainingPollInterval = null;

// ============================================
// TAB SWITCHING
// ============================================

window.switchTab = function(tab) {
  // Update tab buttons
  document.getElementById("tab-check").classList.remove("active");
  document.getElementById("tab-train").classList.remove("active");
  document.getElementById("tab-" + tab).classList.add("active");

  // Update tab content - use direct style manipulation
  if (tab === "check") {
    document.getElementById("content-check").style.display = "block";
    document.getElementById("content-train").style.display = "none";
    loadModels();
  } else {
    document.getElementById("content-check").style.display = "none";
    document.getElementById("content-train").style.display = "block";
  }
};

// ============================================
// MODEL LOADING
// ============================================

async function loadModels() {
  const select = document.getElementById("model-select");

  try {
    const response = await fetch(API_BASE + "/models");
    if (!response.ok) {
      throw new Error("Failed to fetch models");
    }

    const data = await response.json();
    const models = data.models;

    select.innerHTML = "";

    if (models.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No models available";
      select.appendChild(option);
    } else {
      models.forEach(function(model) {
        const option = document.createElement("option");
        option.value = model;
        option.textContent = model;
        select.appendChild(option);
      });
    }
  } catch (err) {
    console.error("Error loading models:", err);
    select.innerHTML = "";
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "Error loading models";
    select.appendChild(option);
  }
}

// ============================================
// VALIDATION (CHECK MODE)
// ============================================

window.submitImages = async function() {
  const select = document.getElementById("model-select");
  const input = document.getElementById("images");
  const files = input.files;

  const modelName = select.value;
  if (!modelName) {
    alert("Please select a model");
    return;
  }

  if (files.length !== 6) {
    alert("Upload exactly 6 images");
    return;
  }

  const formData = new FormData();
  formData.append("model_name", modelName);
  for (let i = 0; i < files.length; i++) {
    formData.append("images", files[i]);
  }

  // UI state
  document.getElementById("loading").style.display = "flex";
  document.getElementById("result").style.display = "none";
  document.getElementById("validate-btn").disabled = true;

  try {
    const response = await fetch(API_BASE + "/validate", {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || "Request failed");
    }

    const data = await response.json();
    showResult(data.success, data.mean_score);
  } catch (err) {
    showResult(false, null, err.message);
  } finally {
    document.getElementById("loading").style.display = "none";
    document.getElementById("validate-btn").disabled = false;
  }
};

function showResult(isPositive, meanScore, customMessage) {
  const result = document.getElementById("result");
  const icon = document.getElementById("icon");
  const message = document.getElementById("message");
  const score = document.getElementById("score");

  result.style.display = "block";

  if (customMessage) {
    icon.textContent = "!";
    icon.className = "icon negative";
    message.textContent = customMessage;
    score.textContent = "";
  } else if (isPositive) {
    icon.textContent = "\u2714";
    icon.className = "icon positive";
    message.textContent = "GOOD PART";
    score.textContent = meanScore !== null ? "Score: " + meanScore.toFixed(4) : "";
  } else {
    icon.textContent = "\u2716";
    icon.className = "icon negative";
    message.textContent = "BAD PART";
    score.textContent = meanScore !== null ? "Score: " + meanScore.toFixed(4) : "";
  }
}

// ============================================
// TRAINING (TRAIN MODE)
// ============================================

window.startTraining = async function() {
  const modelName = document.getElementById("model-name").value.trim();
  const imageFolder = document.getElementById("image-folder").value.trim();

  if (!modelName) {
    alert("Please enter a model name");
    return;
  }

  if (!imageFolder) {
    alert("Please enter an image folder path");
    return;
  }

  // Disable button and show status
  document.getElementById("train-btn").disabled = true;
  document.getElementById("train-status").style.display = "block";
  document.getElementById("train-error").style.display = "none";
  updateTrainStatus("Starting training...", true);

  try {
    const response = await fetch(API_BASE + "/train", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        model_name: modelName,
        image_folder: imageFolder
      })
    });

    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || "Failed to start training");
    }

    const data = await response.json();
    currentTrainingTaskId = data.task_id;

    // Start polling for status
    startStatusPolling();
  } catch (err) {
    showTrainError(err.message);
    document.getElementById("train-btn").disabled = false;
  }
};

function startStatusPolling() {
  // Clear any existing interval
  if (trainingPollInterval) {
    clearInterval(trainingPollInterval);
  }

  // Poll every 2 seconds
  trainingPollInterval = setInterval(pollTrainingStatus, 2000);

  // Also poll immediately
  pollTrainingStatus();
}

async function pollTrainingStatus() {
  if (!currentTrainingTaskId) {
    stopStatusPolling();
    return;
  }

  try {
    const response = await fetch(API_BASE + "/train/" + currentTrainingTaskId + "/status");

    if (!response.ok) {
      throw new Error("Failed to get training status");
    }

    const data = await response.json();

    updateTrainStatus(data.progress, data.status === "running");

    if (data.status === "completed") {
      stopStatusPolling();
      updateTrainStatus("Training completed! Model is now available.", false);
      document.getElementById("train-btn").disabled = false;

      // Clear form
      document.getElementById("model-name").value = "";
      document.getElementById("image-folder").value = "";

      // Refresh model list (for when user switches to Check tab)
      loadModels();
    } else if (data.status === "failed") {
      stopStatusPolling();
      showTrainError(data.error || "Training failed");
      document.getElementById("train-btn").disabled = false;
    }
  } catch (err) {
    console.error("Error polling status:", err);
  }
}

function stopStatusPolling() {
  if (trainingPollInterval) {
    clearInterval(trainingPollInterval);
    trainingPollInterval = null;
  }
  currentTrainingTaskId = null;
}

function updateTrainStatus(message, showSpinner) {
  const statusText = document.getElementById("train-status-text");
  const spinner = document.querySelector("#train-status .spinner");

  statusText.textContent = message;
  spinner.style.display = showSpinner ? "block" : "none";
}

function showTrainError(message) {
  const errorDiv = document.getElementById("train-error");
  errorDiv.textContent = message;
  errorDiv.style.display = "block";
  updateTrainStatus("Training failed", false);
}

// ============================================
// INITIALIZATION
// ============================================

document.addEventListener("DOMContentLoaded", function() {
  // Initialize tab visibility
  document.getElementById("content-check").style.display = "block";
  document.getElementById("content-train").style.display = "none";

  // Load models
  loadModels();
});
