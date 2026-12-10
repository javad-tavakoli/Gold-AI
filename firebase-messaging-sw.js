// Firebase Cloud Messaging service worker for Gold AI.
// Keep this file at the website root.
importScripts("https://www.gstatic.com/firebasejs/10.14.1/firebase-app-compat.js");
importScripts("https://www.gstatic.com/firebasejs/10.14.1/firebase-messaging-compat.js");

firebase.initializeApp({
  apiKey: "AIzaSyC4rHxHTzTEE8XEi6TZbVrwX-txahdwyxg",
  authDomain: "gold-ai-95855.firebaseapp.com",
  projectId: "gold-ai-95855",
  storageBucket: "gold-ai-95855.firebasestorage.app",
  messagingSenderId: "261692362111",
  appId: "1:261692362111:web:22c66454d5560409c01e4a",
  measurementId: "G-7DZG0NVCVC"
});

const messaging = firebase.messaging();

messaging.onBackgroundMessage((payload) => {
  const title = payload?.notification?.title || "Gold AI";
  const options = {
    body: payload?.notification?.body || "هشدار جدید طلا",
    icon: "./icon-192.png",
    data: payload?.data || {}
  };
  self.registration.showNotification(title, options);
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  event.waitUntil(clients.openWindow("./"));
});
