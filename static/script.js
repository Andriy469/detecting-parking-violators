let canvas, ctx, points = [], originalImage = null;
let drawing = false;
let scaleX = 1, scaleY = 1;

window.onload = function() {
    canvas = document.getElementById('canvas');
    ctx = canvas.getContext('2d');

    fetch('/zone_preview_full')
        .then(r => r.blob())
        .then(blob => {
            const img = new Image();
            img.onload = function() {
                originalImage = img;

                const container = canvas.parentElement;
                const width = container.clientWidth;
                const height = (width / img.width) * img.height;

                canvas.width = width;
                canvas.height = height;

                ctx.drawImage(img, 0, 0, width, height);

                scaleX = width / img.width;
                scaleY = height / img.height;

                window.addEventListener('resize', () => {
                    const newWidth = container.clientWidth;
                    const newHeight = (newWidth / img.width) * img.height;
                    canvas.width = newWidth;
                    canvas.height = newHeight;
                    ctx.drawImage(img, 0, 0, newWidth, newHeight);
                    scaleX = newWidth / img.width;
                    scaleY = newHeight / img.height;
                    redrawPoints();
                });
            };
            img.src = URL.createObjectURL(blob);
        })
        .catch(err => {
            console.error('Помилка завантаження кадру:', err);
            alert('Не вдалося завантажити кадр. Спочатку запустіть відео.');
        });

    canvas.addEventListener('click', function(e) {
        if (!drawing) return;

        const rect = canvas.getBoundingClientRect();
        const x = (e.clientX - rect.left) / scaleX;
        const y = (e.clientY - rect.top) / scaleY;

        points.push({x, y});

        ctx.fillStyle = 'red';
        ctx.beginPath();
        ctx.arc(x * scaleX, y * scaleY, 8, 0, Math.PI*2);
        ctx.fill();

        if (points.length > 1) {
            ctx.strokeStyle = 'lime';
            ctx.lineWidth = 5;
            ctx.beginPath();
            ctx.moveTo(points[0].x * scaleX, points[0].y * scaleY);
            for (let i = 1; i < points.length; i++) {
                ctx.lineTo(points[i].x * scaleX, points[i].y * scaleY);
            }
            ctx.stroke();
        }
    });

    document.getElementById('startDraw').onclick = () => {
        drawing = true;
        points = [];
        redrawBackground();
    };

    document.getElementById('clear').onclick = () => {
        points = [];
        redrawBackground();
    };

    document.getElementById('saveZone').onclick = () => {
        if (points.length < 3) {
            alert('Потрібно щонайменше 3 точки');
            return;
        }
        points.push(points[0]);

        fetch('/save_zone', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ points })
        })
        .then(response => {
            if (!response.ok) throw new Error('Серверна помилка');
            return response.json();
        })
        .then(data => {
            alert(data.message);

            if (data.restart_stream) {
                const type = localStorage.getItem('last_source_type') || '2';
                const value = localStorage.getItem('last_source_value') || '';

                fetch('/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                    body: `source_type=${type}&source_value=${encodeURIComponent(value)}`
                })
                .then(() => {
                    window.location.href = '/';
                });
            } else {
                window.location.href = '/';
            }
        })
        .catch(err => {
            console.error(err);
            alert('Не вдалося зберегти зону.');
        });
    };
};

function redrawBackground() {
    if (originalImage) {
        ctx.drawImage(originalImage, 0, 0, canvas.width, canvas.height);
    }
}

function redrawPoints() {
    if (originalImage) {
        ctx.drawImage(originalImage, 0, 0, canvas.width, canvas.height);
    }
    points.forEach((p, i) => {
        ctx.fillStyle = 'red';
        ctx.beginPath();
        ctx.arc(p.x * scaleX, p.y * scaleY, 8, 0, Math.PI*2);
        ctx.fill();

        if (i > 0) {
            ctx.strokeStyle = 'lime';
            ctx.lineWidth = 5;
            ctx.beginPath();
            ctx.moveTo(points[i-1].x * scaleX, points[i-1].y * scaleY);
            ctx.lineTo(p.x * scaleX, p.y * scaleY);
            ctx.stroke();
        }
    });
}