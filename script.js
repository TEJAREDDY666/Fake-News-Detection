// ============================================================
// ELEMENTS
// ============================================================

const newsInput = document.getElementById("newsInput");

const charCount = document.getElementById("charCount");

const statusText = document.getElementById("statusText");

const analyzeBtn = document.getElementById("analyzeBtn");

const clearBtn = document.getElementById("clearBtn");

const loading = document.getElementById("loading");

const resultsSection = document.getElementById("resultsSection");

const finalResult = document.getElementById("finalResult");

const resultIcon = document.getElementById("resultIcon");

const resultDescription =
    document.getElementById("resultDescription");

const agreementScore =
    document.getElementById("agreementScore");

const fakeVotes =
    document.getElementById("fakeVotes");

const realVotes =
    document.getElementById("realVotes");

const totalModels =
    document.getElementById("totalModels");

const articleLength =
    document.getElementById("articleLength");

const modelResults =
    document.getElementById("modelResults");

const historyList =
    document.getElementById("historyList");

const clearHistoryBtn =
    document.getElementById("clearHistoryBtn");

const themeToggle =
    document.getElementById("themeToggle");


// ============================================================
// CHARACTER COUNTER
// ============================================================

newsInput.addEventListener("input", function () {

    const length = newsInput.value.length;

    charCount.textContent =
        `${length.toLocaleString()} / 10,000 characters`;

});


// ============================================================
// ANALYZE NEWS
// ============================================================

analyzeBtn.addEventListener("click", async function () {

    const news = newsInput.value.trim();


    // Check empty input

    if (!news) {

        alert("Please enter a news article first.");

        return;

    }


    // Check minimum length

    if (news.length < 10) {

        alert(
            "Please enter a longer news article."
        );

        return;

    }


    // Show loading

    loading.classList.remove("hidden");

    resultsSection.classList.add("hidden");

    analyzeBtn.disabled = true;

    statusText.textContent =
        "AI models are analyzing...";


    try {


        // Send request to Flask

        const response = await fetch(
            "/predict",
            {

                method: "POST",

                headers: {
                    "Content-Type":
                        "application/json"
                },

                body: JSON.stringify({
                    news: news
                })

            }
        );


        const data = await response.json();


        // Check error

        if (!data.success) {

            alert(data.message);

            return;

        }


        // Display results

        displayResults(data);


        // Save history

        saveHistory(
            news,
            data.result,
            data.agreement
        );


        statusText.textContent =
            "Analysis completed successfully";


    } catch (error) {


        console.error(error);


        alert(
            "Unable to connect to the prediction server."
        );


        statusText.textContent =
            "Analysis failed";


    } finally {


        loading.classList.add("hidden");

        analyzeBtn.disabled = false;


    }

});


// ============================================================
// DISPLAY RESULTS
// ============================================================

function displayResults(data) {


    resultsSection.classList.remove(
        "hidden"
    );


    // Final result

    finalResult.textContent =
        data.result;


    // Agreement

    agreementScore.textContent =
        data.agreement + "%";


    // Statistics

    fakeVotes.textContent =
        data.fake_votes;


    realVotes.textContent =
        data.real_votes;


    totalModels.textContent =
        data.total_models;


    articleLength.textContent =
        data.article_length;


    // Result icon

    if (data.result_class === "fake") {

        resultIcon.textContent = "⚠️";

        resultDescription.textContent =
            "Most AI models classified this article as potentially fake.";

    }

    else if (data.result_class === "real") {

        resultIcon.textContent = "✅";

        resultDescription.textContent =
            "Most AI models classified this article as likely real.";

    }

    else {

        resultIcon.textContent = "❓";

        resultDescription.textContent =
            "The AI models did not reach a clear majority.";

    }


    // Clear previous model results

    modelResults.innerHTML = "";


    // Add individual model results

    for (
        const [model, prediction]
        of Object.entries(data.models)
    ) {


        const row =
            document.createElement("div");


        row.className =
            "model-row";


        const name =
            document.createElement("span");


        name.className =
            "model-name";


        name.textContent =
            model;


        const badge =
            document.createElement("span");


        badge.className =
            "model-badge";


        badge.textContent =
            prediction;


        if (
            prediction === "FAKE NEWS"
        ) {

            badge.classList.add(
                "badge-fake"
            );

        }

        else {

            badge.classList.add(
                "badge-real"
            );

        }


        row.appendChild(name);

        row.appendChild(badge);

        modelResults.appendChild(row);

    }


    // Scroll to results

    setTimeout(
        function () {

            resultsSection.scrollIntoView({
                behavior: "smooth"
            });

        },
        100
    );

}


// ============================================================
// CLEAR INPUT
// ============================================================

clearBtn.addEventListener(
    "click",
    function () {


        newsInput.value = "";


        charCount.textContent =
            "0 / 10,000 characters";


        statusText.textContent =
            "Ready to analyze";


        resultsSection.classList.add(
            "hidden"
        );


        newsInput.focus();


    }
);


// ============================================================
// SAVE HISTORY
// ============================================================

function saveHistory(
    news,
    result,
    agreement
) {


    let history =
        JSON.parse(
            localStorage.getItem(
                "newsHistory"
            )
        ) || [];


    const item = {

        news: news,

        result: result,

        agreement: agreement,

        date:
            new Date().toLocaleString()

    };


    history.unshift(item);


    // Keep last 10

    history =
        history.slice(0, 10);


    localStorage.setItem(
        "newsHistory",
        JSON.stringify(history)
    );


    displayHistory();

}


// ============================================================
// DISPLAY HISTORY
// ============================================================

function displayHistory() {


    let history =
        JSON.parse(
            localStorage.getItem(
                "newsHistory"
            )
        ) || [];


    if (history.length === 0) {


        historyList.innerHTML = `

            <div class="empty-history">

                📊

                <p>
                    No analysis history yet.
                </p>

            </div>

        `;


        return;

    }


    historyList.innerHTML = "";


    history.forEach(
        function (item) {


            const div =
                document.createElement(
                    "div"
                );


            div.className =
                "history-item";


            div.innerHTML = `

                <div>

                    <p>
                        ${escapeHTML(
                            item.news
                        )}
                    </p>

                    <small>
                        ${item.date}
                    </small>

                </div>

                <strong>
                    ${item.result}
                    (${item.agreement}%)
                </strong>

            `;


            historyList.appendChild(
                div
            );


        }
    );

}


// ============================================================
// CLEAR HISTORY
// ============================================================

clearHistoryBtn.addEventListener(
    "click",
    function () {


        localStorage.removeItem(
            "newsHistory"
        );


        displayHistory();


    }
);


// ============================================================
// DARK MODE
// ============================================================

themeToggle.addEventListener(
    "click",
    function () {


        document.body.classList.toggle(
            "dark"
        );


        if (
            document.body.classList.contains(
                "dark"
            )
        ) {

            themeToggle.textContent =
                "☀️";

            localStorage.setItem(
                "theme",
                "dark"
            );

        }

        else {

            themeToggle.textContent =
                "🌙";

            localStorage.setItem(
                "theme",
                "light"
            );

        }

    }
);


// ============================================================
// LOAD SAVED THEME
// ============================================================

const savedTheme =
    localStorage.getItem(
        "theme"
    );


if (savedTheme === "dark") {

    document.body.classList.add(
        "dark"
    );

    themeToggle.textContent =
        "☀️";

}


// ============================================================
// HTML ESCAPE
// ============================================================

function escapeHTML(text) {

    const div =
        document.createElement(
            "div"
        );

    div.textContent =
        text;

    return div.innerHTML;

}


// ============================================================
// LOAD HISTORY ON START
// ============================================================

displayHistory();